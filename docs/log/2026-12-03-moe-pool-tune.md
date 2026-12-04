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

### Amendment (2026-12-03, after #292's reviews, committed before any run it governs)
The rules above stay as committed. #292's review (shady, M2) found that their workload was the MoE pool's best
case: the filler-word prompts route nearly alike. The anatomy's profiled `used` column, the distinct experts a CPU
layer ran a step, had a median of 6.25 at 2 rows and 6.1 at 4 rows on gpt-oss-20b. Uniform routing over 32 experts
with top-4 gives 7.5 and 13.2. "Unique" prompts also gave byte-identical replies: 7 distinct of 8 at C = 4 on bella,
and 13–14 of 16 at C = 8 on the RTX 4090. Rows that route alike share their experts for free (design §4.1). These
changes govern every run from here on:
- **Prompts.** `scripts/m3a_bench.py` defaults to `--prompts diverse` (6138e8d). Each request is one of 18 kinds of
  text: Python, maths problems, French, German, Spanish, Russian, Chinese, a CSV table, JSON records, a recipe, law,
  medicine, sports results, exoplanet data, chemical equations, stock prices, chords and music terms, history. Each
  has its own seeded text and its own instruction.
  - Classic cells: every request of a cell is a different kind (N ≤ 16 < 18).
  - Turn in flight: the 4 sessions are 4 different kinds.
  - The request index leads the prompt, so requests share no prefix beyond a token or two.
  - Each kind's tokens per unit are calibrated on the job's first server (`calib`, a function of the tokenizer
    alone).
  - `--prompts filler` reproduces the old prompts exactly.
- **Distinct replies.** Every cell records its distinct reply md5s. A cell with repeats is reported with its count:
  not dropped, not rerun.
- **D(B), informational.** The pool runs profiled (`AXON_MOE_PROFILE`) with some layers on the CPU, at classic
  C = 2 / 4 / 8, round 0, with both workloads. The 30B runs at `--gpu-experts 40`, gpt-oss at 16. The placement
  changes no bit, so it doesn't change the routing either. The cells record the pool step reports' `used` by rows,
  beside uniform routing's n_e (1 − (1 − k/n_e)^B).
  - The filler cell at round 0, C = 8 sends exactly the prompts of d8b7's r0 C = 8, so its replies must have d8b7's
    md5s.
  - The 4090 pod measures D(B) after the bars' arms, and a failure there doesn't fail the job.
- **RTX 4090 remeasure.** The 4090 section's rules apply unchanged (arms, 2 rounds rotated, classic C = 1 / 4 / 8,
  bars, exactness), with the diverse prompts, on this PR's final code (6138e8d). One booking, ≤ $1.50, every binary
  built on bella and staged first. **Which run closes M3a:** the bars read this run, the representative workload. d8b7 (filler prompts,
  f7c1325) stays in the log beside it as the best case.
- **bella `--timing bella`.** The bella section's rules apply, on the final code (6138e8d, not f7c1325), with these
  changes:
  - The `pool-256-d8` arm is dropped. The anatomy dropped `Kind::Decode`, and `AXON_MOE_DECODE_NB` is gone at
    6138e8d, so the arm would run pool-256 again.
  - The classic cells use the diverse prompts.
  - The inflight cell starts with one unmeasured warm-up: the 3 background turns (16 out), then a turn of 256 new
    tokens on session 0 once they stream. Without it, a fresh pool hasn't learned a prompt token's cost, and a busy
    step feeds `SEED_CHUNK` = 512 tokens whatever the floor (review S5: the anatomy's 64- and 256-token turns went
    in whole). The warm-up teaches that cost, so the floor applies to the measured pairs.
  - Every arm runs `AXON_SERVE_TRACE`, so the log can show each measured turn's chunks.
- **Measured binaries before this amendment (review S2, a declared deviation).** The anatomy (fa5d) and the 4090 run
  (d8b7) measured f7c1325, not the PR's code. On the default path the two are the same. Unset,
  `AXON_MOE_DECODE_NB` makes `batch_kind` take `nb <= 0`, which is false, so it picks `Kind::Wide`, and `Pool::run`
  is `run_in(Kind::Wide)`. The profile's columns did change since: launch accounting, and `used` per pass in a feed.
  Every run from here on measures 6138e8d.

## What changed
- `AXON_MOE_PROFILE` covers a pool's steps and feeds (`src/cuda/qwen2/moe.rs`): steps summed by their rows, a report
  every 64 steps of that many rows, with the `launch` (host issue time) and `used` (distinct experts a CPU layer ran)
  columns. A profiled step is never captured and gives the same bits (`moe_pool_graphs`).
- `AXON_MOE_DECODE_NB` (the anatomy's switch, f7c1325) is gone again (943e149): the rule below dropped `Kind::Decode`.
  `src/model/moe.rs` is main's.
- No floor constant: the MoE default is 256, main's. The anatomy made it provisional and the bella timing run
  (441e, below) confirmed it.
- `serve_moe_short_ctx` (#291 review), `scripts/m3a_bench.py` (the bench client).
- After the reviews (e8e2cf1, 6138e8d):
  - With `AXON_MOE_PROFILE` off, a pool step's profiling reads no clock (gpt-5.6-sol's MUST: `moe_ffn` read it twice
    a MoE layer).
  - `launch` now counts every layer's issue. A GPU segment starts right after the previous layer's experts were
    handed over, so their resident experts and x += y are issued in it. Before, that issue time fell into `rest`.
    `moe_pool_graphs` asserts 0 < launch < GPU segment for every profiled layer. That is a column guard: it holds
    by construction, so it catches a swapped column, not a misplaced mark like S3's. A new mutant (`launch`) checks
    that test.
  - A feed's `used` is per pass.
  - The bench's diverse prompts (the amendment above).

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
- **PR D (segment graphs): closed.** At f7c1325, `launch` was not an upper bound, contrary to what the rule
  says (review S3). It missed the host's issuing of a layer's resident experts and its x += y, which fell into
  `rest`. The honest bound is launch + rest: 0.414 + 1.974 = 2.38 ms, **4.9 %** of a mixed 4-row step's 48.47 ms
  wall (median; max 5.2 %). That is under the 8 % threshold, so PR D stays closed. `launch` alone was 0.86 %. Since
  6138e8d, `launch` counts every layer's issue and `rest` holds only the head's. The steps are CPU-expert bound:
  experts are 65 % of a 4-row step's wall, GPU segments 30 % (filler prompts, D(4) = 6.1; on diverse prompts the
  experts' share is higher, as on the 4090's gpt-oss: 85 % of a 4-row step against 83 % on filler).
- **Distinct experts a step, D(B), at f7c1325 (review M2).** The profiled `used` column, the distinct experts a
  CPU layer ran per step, from the 64-step reports:

| rows | reports | measured D(B), median (mean) | uniform routing, 32 experts top-4 |
|---|---|---|---|
| 2 | 8 | 6.25 (6.45) | 7.5 |
| 4 | 7 | 6.1 (6.1) | 13.2 |

  D(4) < D(2): the 4 rows route nearly alike. The replies agree, with 7 distinct md5s of 8 at C = 4 on every arm. The
  filler prompts are close to the best case of design §4.1, where rows route identically. The amendment's diverse
  prompts replace them for every later run.
- **Classic cells (review M1; indicative, not a bar: a normal job, co-tenants allowed):**

| arm | C = 1 | C = 2 | C = 4 | C = 4 / C = 1 | TTFT p50 C = 4 | ITL p99 C = 4 |
|---|---|---|---|---|---|---|
| pool (t256) | 34.3 | 32.0 | 40.1 | **1.17x** | 5.19 s | **1,699 ms** |
| pool (prof) | 31.5 | 29.7 | 37.5 | 1.19x | 5.77 s | 1,887 ms |
| main | 32.7 | 32.3 | 32.2 | 0.98x | 27.35 s | 25 ms |

  (agg tok/s.) At this placement, bar 3 (C = 4 ≥ 1.4x the pool's C = 1) **looks at risk on bella**. The anatomy's
  1.17x sits just above the plan's kill line (< 1.15x), and C = 2 is *below* C = 1. The pool's ITL p99 at C = 4 is
  1.7 s, where main's is 25 ms: decoding streams stall behind admitted prompts' chunks. Two caveats:
  - The kill condition needs no TTFT gain as well. On TTFT the pool is far ahead: the in-flight 64-token turn starts
    in 0.68 s against main's 12.4 s, and C = 4's TTFT p50 is 5.2 s against 27.3 s. So only the kill condition's
    throughput half is close, not its TTFT half.
  - These rows routed nearly alike (above), which flatters the pool. The diverse prompts will tell.

  The bella timing run decides bar 3.
- **The floor (provisional): 256, main's.** The turn in flight (one pair a size; diff = in-flight TTFT - alone TTFT,
  bg = the 3 decoding streams' ITL during the turn's prefill):

| floor | 64 diff | 256 diff | 1,110 diff | 64 in-flight TTFT | bg ITL p99 (64 / 256 / 1,110) |
|---|---|---|---|---|---|
| 64 | 161 ms | 99 ms | 1,824 ms | 694 ms | 539 / 1,777 / 856 ms |
| 128 | 28 ms | -6 ms | 1,057 ms | 636 ms | 583 / 1,832 / 997 ms |
| 256 | 109 ms | 173 ms | -85 ms | 682 ms | 625 / 2,030 / 2,486 ms |
| main | 11,713 ms | 12,345 ms | 12,812 ms | 12,367 ms | 25 / 23 / 24 ms |

  What the anatomy suggests (a normal job never decides a bar; the bella timing run does):
  - **Bar 1's absolute part.** It looks out of reach at `--gpu-experts 14` on this laptop. The 64-token turn's
    in-flight TTFT is 636–694 ms against the 0.5 s bar, but the same turn alone already takes 533–654 ms (main:
    654 ms): 71 new tokens through 10 CPU expert layers.
  - **The fallback.** If no floor meets bar 1, the rule falls back to the lowest 1,110-token difference, which
    suggests 256.
  - **The −85 ms difference at 256 is an outlier pair.** Floor 256's alone run took 8.30 s, against 7.34–7.83 s on
    the other arms. Against those, the in-flight 8,216 ms gives +385 to +872 ms, a coin flip on the 0.5 s line.
  - **The mechanism fits the ordering.** A 1,110-token prompt waits one decode step per chunk: 5 chunks at 256, 9 at
    128, 18 at 64.
  - **Only the 1,110-token cell compared floors (review S5).** The t64 and t128 servers ran only the in-flight cell,
    on fresh pools. Alone turns and priming run solo, so they never teach the prompt cost, and the background turns'
    ~71-token feeds are under `LEARN_MIN` (128). So every busy 64- and 256-token turn was fed `SEED_CHUNK` = 512
    tokens at once, whatever the floor. The data shows it: during the 256-token turn, the background ITL p99 at
    floors 64 / 128 is 1,776 / 1,832 ms, against in-flight TTFTs of 1,827 / 1,870 ms, one gap covering the whole
    prefill. The 1,110-token turn's first 512-token feed taught the cost, so its later chunks did follow the floor.
    The amendment's warm-up fixes this for the timing run.
  - **Floor 256's trade (review S7).** It has the worst background ITL p99 during the 1,110-token turn: 2,486 ms,
    against 856 ms at floor 64. The fallback rule ignores ITL by design. As a provisional default, 256 stalls every
    decoding stream for about 2.5 s behind a long prompt at this placement.
  - Follow-up (not this PR): a fresh MoE pool's first in-flight feed is 512 tokens whatever `--prefill-chunk` says.
    At this placement that stalls every decoding stream for about 3.6 s.

### RTX 4090 pod: 1202-221105-d8b7 (`--timing 4090`, secure, FOREIGN_GPU 0 % over 13 samples)
f7c1325 (pool, `--parallel 8`) vs main c0aeb44 (one at a time), Qwen3-30B-A3B-Instruct-2507 Q4_K_M at
`--gpu-experts auto`. The banner says `48 of 48 expert layers resident on the GPU (16.35 GiB)` at `--ctx 8192` (the
first probe). 2 rounds, rotated. Exactness: 84 of 84 requests have the same md5 on main and the pool, round by round.

| cell | main r0 / r1 | pool r0 / r1 | pool TTFT p50 | main TTFT p50 |
|---|---|---|---|---|
| C = 1 agg tok/s | 228.8 / 226.7 | 227.7 / 226.6 | 52 ms | 48 ms |
| C = 4 agg tok/s | 229.0 / 227.7 | 477.5 / 500.0 | 100-151 ms | 3.40 s |
| C = 8 agg tok/s | 229.0 / 227.2 | 820.4 / 820.4 | 203-206 ms | 7.87-7.91 s |

- **Bars: all met, on the filler prompts: the best case, not the closing number (amendment).** C = 8 / the pool's
  C = 1 = 820.4 / 227.1 = **3.61x** (bar 2.5x). Pool C = 1 / main's C = 1 = 227.1 / 227.7 = 0.997 (bar 0.95). TTFT
  p50 at C = 8: 0.20 s (bar < 1 s). C = 4: 2.15x.
- **The workload behind 3.61x.** Unique prompts gave repeated replies: 13 and 14 distinct of 16 at C = 8 (r0, r1),
  8 and 7 of 8 at C = 4, and 4 and 3 of 4 at C = 1. Design §4.3 said 2.5x at C = 8 needs routing at least 15 % below
  uniform, and its best row was 3.0x; 3.61x is above that best case, which is what near-identical routing would
  produce. That doesn't prove the workload explains the gap, so the remeasure with the diverse prompts decides
  (below).
- The pool's ITL p99 at C = 8 is 56 ms (main 4.6 ms). That's decoding streams stalled behind newly admitted prompts'
  prefill chunks. Recorded, not a bar.
- gpt-oss-20b at 24 of 24 resident, `--ctx 8192`, one round (informational): pool C = 1 / 4 / 8 = 147.7 / 317.0 /
  549.5 tok/s (C = 8: 3.72x its C = 1) vs main 148.4 / 148.7 / 148.7. TTFT p50 at C = 8: 0.18 s vs 12.13 s. ITL p99
  at C = 8: 90 ms.

### RTX 4090 remeasure, diverse prompts: 1203-071520-75d5 (`--timing 4090`, secure, FOREIGN_GPU 0 % over 35 samples)
The closing run (amendment). 6138e8d (pool, `--parallel 8`) vs main c0aeb44 (one at a time), Qwen3-30B-A3B-Instruct-2507
Q4_K_M at `--gpu-experts auto`. The banner says `48 of 48 expert layers resident on the GPU (16.35 GiB)` at `--ctx 8192`
(the first probe). 2 rounds, rotated; one booking, 1 h at $0.89.
- **Exactness:** 84 of 84 requests have the same md5 on main and the pool (the 30B's 2 rounds and gpt-oss's one).
- **Distinct replies:** every cell's replies are distinct: 16 of 16 at C = 8, 8 of 8 at C = 4, 4 of 4 at C = 1.
- **Early stops:** some replies stop before 256 tokens on EOS: 4 of the 30B's 56 requests an arm, and 2 of gpt-oss's
  28. They are the same requests on both arms.

| cell | main r0 / r1 | pool r0 / r1 | pool TTFT p50 | main TTFT p50 | pool ITL p99 |
|---|---|---|---|---|---|
| C = 1 agg tok/s | 227.5 / 226.7 | 225.5 / 225.5 | 57-60 ms | 56-58 ms | 4.3 ms |
| C = 4 agg tok/s | 228.3 / 227.4 | 367.5 / 386.6 | 113-116 ms | 2.63-3.43 s | 10.2-10.4 ms |
| C = 8 agg tok/s | 228.8 / 227.4 | 542.4 / 531.1 | 123-175 ms | 7.75-7.87 s | 59.9-60.7 ms |

- **Bars:**
  - C = 8 / the pool's C = 1 = 536.7 / 225.5 = **2.38x** (medians of the 2 rounds; per round 2.41x and 2.36x). The
    2.5x bar is **missed**. The result sits inside §6.4.8's 2.2–2.5x band.
  - Pool C = 1 / main's C = 1 = 225.5 / 227.1 = 0.993 (bar 0.95): **met**.
  - TTFT p50 at C = 8: 0.12–0.18 s (bar < 1 s): **met**. Main's is 7.8 s.
  - C = 4 / C = 1 = 1.67x.
- **Against d8b7, the filler prompts' best case:** C = 8 drops from 820 to 537 tok/s, so 3.61x becomes 2.38x. C = 1 is
  unchanged (227).
- **D(B), informational.** The pool ran profiled at `--gpu-experts 40` (8 CPU layers), round 0. At C = 8, the 8-row
  steps' distinct experts a CPU layer ran, out of 128 (top-8), medians of 7 reports:
  - diverse: 46.7, against uniform routing's 51.6 (9.5 % below);
  - filler: 18.5 (64 % below).

  Design §4.3 put 2.5x at C = 8 at routing at least 15 % below uniform. The diverse prompts are 9.5 % below, and the
  measured 2.38x fits that model.
- **The filler cell's check:** its r0 C = 8 replies equal d8b7's r0 C = 8 pool replies, 16 of 16. f7c1325 to 6138e8d,
  and all resident to 8 CPU layers, gave the same bits.
- **`launch` on this placement, informational.** In the 30B's profiled 8-row steps, the host's issue time was 4.4–5.0 %
  of a step's wall on the diverse prompts (61–69 ms steps), and 6.4–8.5 % on the filler (35–46 ms steps). PR D's rule
  reads bella's mixed 4-row step and stays closed. A fast GPU with a few CPU layers comes near its 8 %; recorded in #293.
- **gpt-oss-20b, informational.** 24 of 24 resident, `--ctx 8192`, one round. Pool C = 1 / 4 / 8 = 147.0 / 257.1 /
  369.8 tok/s, so C = 8 is **2.52x** its C = 1 (d8b7, filler: 3.72x). Main: 148.1 / 148.0 / 147.7. TTFT p50 at C = 8 is
  0.44 s, against main's 10.83 s. ITL p99 at C = 8 is 76 ms. D(8) at `--gpu-experts 16`: 18.4 of 32 on the diverse
  prompts, against uniform's 21.0 (12 % below); the filler's is 7.5.

### bella, `--timing bella`: 1203-071627-441e (CLEAN)
- **Earlier attempts:** 1202-213922-594d exited with rc 125 at 06:29 12-03 without running, because `timing.sh` had
  been edited after the submit. The foreman's resubmit, 1203-062928-9ab5, was killed before it measured anything: it
  would have measured the filler prompts on f7c1325.
- **This run:** 6138e8d vs main c0aeb44, under the amended rules, 08:11–09:24 12-03.
  - The owner was idle throughout (no X input since the start). FOREIGN_GPU was max 13 %, mean 0.9 % over 767
    samples; the top process was Xorg.
  - Every server's banner says `14 of 24 expert layers resident on the GPU (5.55 GiB)`, ctx 32768.
  - 3 rounds of the 4 arms, in rotated order.
- **Exactness:** every key has the same md5 on all 4 servers: 231 keys, 924 replies.
  - The keys are 96 classic requests, plus the in-flight cell's turns (alone and in flight) and its background turns.
  - Every classic cell's replies are distinct, and so are the background turns: 27 of 27 an arm a round.
  - 32 of 384 classic replies stop before 256 tokens (EOS). They are the same requests on every arm.
- **The floor applied (S5).** The trace shows no 512-token seed feed. Every feed in a step beside 3 or more decoding
  rows was at most 1.5x the floor: the largest were 368, 162 and 96 tokens at floors 256, 128 and 64. The 64-token
  turns (83–93 new tokens) went in whole. The warm-up did its job.

Classic cells (agg tok/s, medians of the 3 rounds):

| arm | C = 1 | C = 2 | C = 4 | C = 8 | C = 4 / C = 1 | TTFT p50 C = 4 | ITL p50 / p99 C = 4 |
|---|---|---|---|---|---|---|---|
| main | 49.05 | 49.72 | 49.30 | 48.37 | 1.01x | 16.72 s | 13.9 / 15.7 ms |
| pool-256 | 49.34 | 49.73 | 58.84 | 56.86 | **1.19x** | 2.59 s | 43.0 / 782 ms |
| pool-128 | 47.76 | 49.13 | 57.68 | 55.52 | 1.21x | 2.79 s | 43.1 / 440 ms |
| pool-64 | 49.03 | 48.31 | 55.58 | 53.79 | 1.13x | 2.55 s | 43.6 / 254 ms |

The turn in flight. diff = TTFT(in flight) − TTFT(alone), p50 of 9 pairs. bg = the 3 decoding streams' ITL p99 during
the turn's prefill, median of the rounds:

| arm | 64 diff | 256 diff | 1,110 diff | in-flight TTFT p50 (64 / 256 / 1,110) | bg ITL p99 (64 / 256 / 1,110) |
|---|---|---|---|---|---|
| pool-256 | 54 ms | 42 ms | 237 ms | 385 / 941 / 3,727 ms | 375 / 919 / 1,187 ms |
| pool-128 | 56 ms | 137 ms | **715 ms** | 380 / 1,045 / 4,199 ms | 386 / 540 / 484 ms |
| pool-64 | 56 ms | 290 ms | **1,413 ms** | 382 / 1,180 / 4,904 ms | 363 / 374 / 286 ms |
| main | 7,679 ms | 7,883 ms | 7,898 ms | 8,032 / 8,753 / 11,388 ms | 16 / 16 / 16 ms |

- **The floor: 256, main's, confirmed.**
  - Only floor 256 meets bar 1 at every turn size. At 128 and 64 the 1,110-token turn's difference is 715 and
    1,413 ms. A long prompt waits one decode step a chunk. The trace shows the 1,110-token turn going in 4 chunks at
    256, 9 at 128 and 18 at 64.
  - The rule picks among the floors that meet bar 1. That is 256 alone, so there's no tie to break.
  - No constant lands: the measured binary is the PR's, and the gates at 6138e8d stand.
- **Bar 1 (TTFT, primary): met at floor 256.**
  - The differences are 54 / 42 / 237 ms, all ≤ 0.5 s.
  - The 64-token turn's in-flight TTFT p50 is 385 ms, ≤ 0.5 s.
  - Alone, that turn takes 321 ms. The anatomy measured 533–654 ms (main's alone turn too: 654 ms), on a normal job
    with co-tenants and filler prompts. Alone turns run on the single-request path, so no seed was involved.
  - Main's turn in flight waits for the 3 background turns, which costs it 7.7–7.9 s.
  - Cache reuse (the rule reports it): every pool turn reused its session's 6,006–6,008 tokens. Main's in-flight
    turns reused 5,952 (27 of 27; alone 6,006), a page short: about 54 more tokens to prefill, small next to the wait.
- **Bar 2 (one stream): met.** 49.34 / 49.05 = 1.006.
- **Bar 3 (throughput, secondary): missed.**
  - C = 4 / C = 1 = 58.84 / 49.34 = **1.19x**, against the 1.4x bar. Per round: 1.17x, 1.21x, 1.13x.
  - The kill condition doesn't fire. It needs both halves, and the TTFT half isn't close: the pool's in-flight TTFT
    p50 is below main's at every turn size, 0.39 / 0.94 / 3.73 s against 8.03 / 8.75 / 11.39 s (about 20x at the
    64-token turn). On throughput, the median of 1.19x is above the 1.15x line, but one round (1.13x) is below it.
- **Why bar 3 misses: a decode step slower than its expert reads explain, then the classic cell's prefill.**
  (Corrected after shady's review of 87d6250: an earlier version blamed routing and called 1.4x a ceiling. It is
  the floor.)
  - **Decode alone gains 1.30x.** A 4-row step's ITL p50 is 43.0 ms against a lone row's 14.0 ms: 4 tokens for
    3.07x the time, so 4 × 14.0 / 43.0 = 1.30x.
  - **That's below the lowest gain this routing allows.** On the 4090's profiled gpt-oss (8 CPU layers, the same
    model on the same prompt kinds), a 4-row step's CPU layer ran 11.4 distinct experts, against 4 for one row
    (uniform routing: 13.2). So a 4-row step reads about 2.85x one row's expert weights. If those reads were the
    whole step, 4 rows would gain 4 / 2.85 = 1.40x. The rest of the step (GPU attention and router, the head) grows
    by less than 2.85x from 1 row to 4, which pushes the gain above 1.40x. So 1.40x is a floor, and bella's 1.30x
    sits under it.
  - **The 2 rows say the same.** A 2-row step is 28.0 ms, 2.0x a lone row, against D(2) / D(1) = 7.3 / 4 = 1.83x.
  - **So does the 4090's profile.** A 4-row CPU layer's expert time grows less than D does: diverse against filler
    prompts, 68.3 / 49.6 ms = 1.38x, for D = 11.3 / 6.2 = 1.82x.
  - **So the extra cost is outside the expert reads.** Either something else in a pool step grows with rows, or
    the single-request path that a lone row takes (C = 1 runs there) is cheaper than a pool step. §4.3's 2–3 ms of
    ungraphed launches for B ≥ 2 is the first suspect. §4.3 predicted 42–43 ms and 1.28–1.32x for uniform routing.
    The measured routing is 14 % below uniform, so the step should have been faster than that.
  - **The prefill takes 1.30x down to 1.19x.** At C = 1 a request's TTFT p50 is about 1.55 s of about 5.1 s. Its
    ~540-token prompt is already one batched pass, so the pool can't amortize it. The walls decompose:
    - C = 1: 4 × (1.55 + 255 × 0.014) ≈ 20.5 s (measured 20.4 s).
    - C = 4: 8 × 1.55 s of prefill plus 512 four-row steps × 43 ms ≈ 34.4 s (measured 34.4 s).
  - **Bar 3's calibration.** The bar reads this cell, but it was calibrated on §4.3's decode-only 1.4x. Even a
    1.40x decode would read about 1.25x here.
  - The follow-up #293 holds this.
- **The floor's trade, recorded.** Floor 256 keeps the TTFT bar, but it stalls the decoding streams the most during a
  long prefill.
  - Background ITL p99 during the 1,110-token turn is 1.19 s at 256, against 0.48 s at 128 and 0.29 s at 64.
  - Classic ITL p99 at C = 4 is 782 ms at 256, against 440 and 254 ms.
  - The rule puts TTFT first (§6.4.1). The trade goes to #293.

## Verdict (M3a)
- **Exactness:** every reply is the same on every arm on both machines: bella's 924, the 4090's 84, and the filler
  cell's 16 against d8b7.
- **TTFT (primary, §6.4.1): met.**
  - bella: bar 1 is met at floor 256.
  - The 4090: TTFT p50 at C = 8 is 0.12–0.18 s, under 1 s.
- **One stream: met** on both: 1.006x on bella, 0.993x on the 4090.
- **Throughput (secondary, §6.4.8):** the 4090 lands at **2.38x** with the diverse prompts. That's inside 2.2–2.5x, and
  the TTFT bar is met, so **M3a closes with the gap recorded** and a follow-up: #293.
  - bella's bar 3 is missed at 1.19x.
  - The plan's kill condition doesn't fire, so it doesn't block M3b.
- **Floor:** 256, with no constant. The pool stays opt-in (§6.4.4: `--parallel N ≥ 2`).
