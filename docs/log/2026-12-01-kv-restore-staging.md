# Cache images: a kept, double-buffered pinned staging (PR #287)

- Date: 2026-12-01. Branch: feat/kv-restore-staging. Base: main 9aac868 (#285 merged). Code: c0f37a7 (the same code
  as 1799c6e, which was stacked on #285's f304c48), then 2109dcb (shady's review: one soundness fix, a fence test,
  shutdown and failure-path hardening, two bench lines), then 055cfdc (gpt-5.6-sol's second-family review: a
  staging half is freed only after a fence that succeeded). Status: draft.
- Pick: plan §4 M1, amended 12-01 (`specs/multiuser-bigmodels-plan.md`): M1 closes with #285 plus a restore-speed
  follow-up. This is that follow-up's cheap half. The bigger half (the one cache's tier kept in pinned pages) is
  designed below, not built.

## Why
Every cache-image copy goes through `kvio::Rows::load` / `save`: `serve --cache-ram`'s one-cache tier, `chat
--session`, kvsave files. Up to #285 each call did this:
- It allocated (`cuMemHostAlloc`) and zeroed up to 64 MiB of page-locked memory. That is 61.8 ms MEASURED on a pod
  (`2026-10-27-kv-ram-tier.md`) and about 14 ms on bella (that log's estimate).
- Then, per 64 MiB round and one step after another, it ran the host copy (source to pinned), the DMA (a 2D copy per
  region per page), and a wait for the whole stream.

On #285's mechanics run (pruned Qwen3-30B-A3B, job 410c), a ~20k-token restore of ~120 MB took ~35 ms, about 3.4 GB/s.

## What changed
- `src/cuda/mod.rs`: the `Gpu` keeps two page-locked staging halves (`Gpu::stage_half`), each with an event
  recorded after the copies last enqueued to or from it.
  - A half is lent as a `StageBuf`: a `HostBuf` that frees nothing, lent only after its event has fired, to one
    holder at a time. Copies are enqueued through `&HostBuf` (`Deref`), and the host reaches the bytes through
    `StageBuf::bytes_mut`, which waits for the half's event first. `StageBuf::fence` records the event early.
  - Dropping a `StageBuf` with copies enqueued records the event, so an error between the enqueue and the record
    can't leave the half unfenced. If the record fails, the drop waits for the stream. If that fails too, the half
    is retired: it stays lent, `stage_half` refuses it, and it is freed only after a stream wait that succeeded.
  - A half is allocated (zeroed) on first use and reallocated when a round needs more. `Gpu::drop` waits for the
    stream, then frees both before the stream is destroyed: each half only after a fence that succeeded (its
    event, else a stream wait); a half no fence succeeds on is leaked, with one warning a process (055cfdc).
  - It lives on the `Gpu`, not the net, because a `RefCell<Staging<'g>>` in `CudaQwen2` would make the net
    invariant over `'g`, and existing tests rely on its covariance.
- `src/cuda/qwen2/kvio.rs`: rounds of 16 MiB (at least one page) alternate between the halves.
  - `load`: the host fills one half with round k while round k−1's host-to-device copies run from the other. It
    returns once the bytes have landed, on errors too.
  - `save`: round k's device-to-host copies run while the host writes out round k−1's half. A half stays lent from
    its copies until its bytes are written out. Nothing is in flight when it returns.
- Kept memory: 2 × 16 MiB page-locked per `Gpu` once an image has been saved or restored (more if one 64-position
  page is bigger than a half).
- No bits change: the same bytes move to the same rows, and no kernel, layout or identity changes.

## Review (shady, 7/10 SHIP-AFTER-FIXES at ab1863f) and what 2109dcb does about it
- **MUST 1, soundness.** `DerefMut` on `StageBuf` handed out a `&mut HostBuf` that safe code could move out of
  (`mem::replace`, `mem::swap`). Its drop would then free the kept memory while the `Gpu` still owned it, a
  use-after-free and a double free. Fixed:
  - The `DerefMut` is gone.
  - `HostBuf::copy_from` and `copy_2d_from` take `&self`. That is sound because the host reaches a `HostBuf`'s
    bytes only through `bytes_mut(&mut self)`, which waits for the copies first.
  - `Rows::page` takes `&HostBuf`, and `StageBuf::bytes_mut` forwards.
- **MUST 2, a test that fails without the fence.** No earlier test could tell the fence was there: a 16 MiB copy
  finishes before the host has filled the other half.
  - New `kvio::tests::staging_fenced_behind_a_held_stream`. It holds the main stream ~50 ms with the `bw_spin`
    kernel before a save and before a load (gpt-oss's 48 KiB a position, 8 rounds), so every copy waits behind it
    while the host goes on.
  - Mutation-checked on bella. With `settle_mem`'s `cuEventSynchronize` replaced by `let r = 0` (a scratch copy of
    the tree, never committed):
    - job 1201-170936-341a: the real binary passes, and the mutant fails at "save behind a held stream" (it wrote
      out the halves' stale bytes);
    - the load half on its own: job 1201-182211-1581 (MUTANT3), with both save asserts and the load's timing
      assert turned into prints, so only the load's bytes decide: the mutant fails at "load behind a held stream"
      (MUTANT3 OK; its prints: save held 17.7 ms with the bytes wrong, load held 9.6 ms). Job 1201-172323-5404
      (MUTANT2) had tried this and failed as a harness bug: it still asserted the save's timing, which fired at
      18.9 ms (in 341a the same assert had passed, so the mutant's timing varies);
    - `staging_kept_across_calls` and `rows_round_trip_multi_round` pass on the mutant (job 341a), which is
      shady's point.
- **MUST 3, the docs' claim "the ~11 GB/s host copy is the limit".** It was wrong as written. The bench now times
  #285's serial loop with its buffer kept, and the bare host copy; see Results.
- **SHOULDs:**
  - `Gpu::drop` waits for the stream first, so a `mem::forget`'d `StageBuf` can't have its half freed mid-copy.
  - `stage_release` (tests) asserts that nothing is lent.
  - A half whose fence and fallback wait both fail is retired.
  - The save path's gap between a round's copies and its drain is closed: the half stays lent, so a writer that
    used this `Gpu`'s staging would get an error instead of another round's bytes. That also removes the drain's
    re-lend, which was shady's grow NIT.
- **NITs:**
  - `stage_half` binds before allocating, so a failed bind leaks nothing.
  - It asserts `i < 2`.
  - The module docs note that the `RefCell` makes `Gpu` !Sync.
- **Not done here: the pod comparison (SHOULD 4).** The serial-vs-double-buffered comparison on a pod waits for a
  pod that is up anyway; no spend for it now. It is a follow-up on #286.

## Second-family review (gpt-5.6-sol, SHIP-AFTER-FIXES at fc84fde, no MUST) and what 055cfdc does about it
PR comment 7329602418. It verified shady's fixes in the code and found two SHOULDs on CUDA error paths.
- **SHOULD 1, fixed in 055cfdc: a failed shutdown fence did not keep a half from being freed.** `Gpu::drop` ignored
  its stream wait's result, and `free_stage` called `free_mem` after a wait that had only been attempted. So a half
  retired by `StageBuf`'s drop (event record and stream wait both failed) could be freed under a DMA that might
  still run.
  - Now `free_stage` frees a half only after a fence that succeeded: its event (`settle_mem`, when it is not lent),
    else a wait for the whole stream. If neither succeeds, or the context can't be bound, the half is leaked, with
    a warning once a process. A bounded leak at teardown is safer than freeing page-locked memory a DMA may use.
  - The comments on `StageMem::lent`, `StageBuf`'s drop, `free_mem` and `Gpu::drop` now say "a wait that
    succeeded".
  - Test `kvio::tests::staging_freed_only_after_a_fence`. The `Gpu`'s driver table is the real one with
    `cuEventRecord` and `cuStreamSynchronize` failing on demand and `cuMemFreeHost` logging what it frees. No
    fault-injection hook was needed: `Driver` is a table of fn pointers and the test sits under `cuda`. A half
    dropped with a copy enqueued while both fail is retired. Then `Gpu::drop` runs with the wait still failing,
    and the half must not be freed (the test frees it after, through a second `Gpu` holding the primary context).
    With the wait back, the same sequence must free it.
  - Mutation check: job 1201-184951-f3f0 ran the test on a scratch tree with 2109dcb's `free_stage` (it must fail
    at "the half is leaked, not freed"), and the staging tests on the release and debug binaries.
    - f3f0 said FENCE FAIL because of a harness bug, not the code. On both 055cfdc builds the new test passed
      ("test result: ok. 3 passed"), and the mutant failed at the leak assert, as it must. The test's own leak
      warning printed between "test ...staging_freed_only_after_a_fence ..." and "ok", so `fence.sh`'s same-line
      grep for "... ok" missed the pass.
    - Harness fix: `fence.sh` now runs the new test alone (`--exact`) and passes it on rc 0 plus "test result: ok. 1
      passed". It still requires rc 0 from the staging tests. Re-run once as job 1201-194454-e62d, same binaries.
- **SHOULD 2, not here: cleanup results discarded.** In `stage_half`'s growth and its event-creation rollback,
  `cuEventDestroy_v2` and `cuMemFreeHost` results are dropped after the `StageMem` is gone. Moved to #286, with the
  same pattern in `HostBuf`'s drop (on main before this PR: it frees after a stream wait whose result it ignores).

## Verification
- Tests:
  - `kvio::tests::staging_kept_across_calls` runs three shapes, then the first one again: gpt-oss's 48 KiB a position
    at 7 and at 8 rounds (either half last), and 24 MiB pages, larger than a half (the halves grow). Each image
    equals the one through a fresh staging, and each load puts back exactly its rows. A source that ends early
    errors, leaves nothing in flight, and the next load is whole. A half is lent once at a time.
  - `kvio::tests::staging_fenced_behind_a_held_stream` and `staging_freed_only_after_a_fence` (above).
  - `rows_round_trip_multi_round` runs 5 rounds (was 2). Every save/restore test in kvsave, the chat sessions, the
    MoE image and the tier goes through the new path.
- Targeted run at 2109dcb, release: job 1201-170537-d558, 50 passed and 0 failed. It covered kvio, kvsave, the MoE
  image, sessions, cache_ram, the slot view and paged kvsave. Earlier at 1799c6e: 838a / a657, 49 and 49.
- Clippy `-D warnings` (lib, tests, bin) and rustfmt were clean at 2109dcb and at 055cfdc.
- The gates at the PR head are in the PR body with their job ids: the fast tier, md5 against main and the full tier.

## Results: bandwidth (bella, MEASURED)
Two normal jobs, not timing:
- **1201-094809-e0be:** #285 vs 1799c6e.
- **1201-170538-2f2e:** main 9aac868's code (c9ab7db's test binary) vs 2109dcb, with the new lines.

Both ran `kvio::tests::bandwidth --ignored` at `AXON_BW_CTX=16384`: 56 arrays of 1 KiB rows, 0.875 GiB (0.94 GB),
about one gpt-oss-20b restore of ~18.7k positions. The two binaries ran alternately, 3 reps each, and the table
gives medians over reps.
- Host: RTX 5070 Ti Laptop GPU, driver 620.70.06, Core Ultra 9 275HX (36 MiB L3), glibc 2.44.
- 10 of 158 pmon samples in 2f2e showed foreign load over 25 % SM (Xorg, synaps-desktop).

| path (0.94 GB), 2f2e | main (#285) | this PR |
|---|---|---|
| `save()` to RAM, staged (the product path) | 101.3 ms, 9.27 GB/s | 88.8 ms, **10.59 GB/s** |
| `load()` from RAM, staged (the product path) | 101.3 ms, 9.27 GB/s | 83.9 ms, **11.20 GB/s** |
| `load()` from 64-position pages (the tier's reader) | — | 83.2 ms, 11.29 GB/s |
| `save()` / `load()`, this code with a fresh staging per call | — | 94.0 / 92.3 ms |
| `save()` / `load()`, **#285's serial loop, its 64 MiB buffer kept** | — | **83.4 / 84.2 ms** |
| bare memcpy, RAM → a pinned half, 16 MiB at a time (no DMA) | — | 78.2 ms, 12.0 GB/s |
| bare memcpy, a pinned half → RAM, 16 MiB at a time | — | 85.7 ms, 11.0 GB/s |
| raw H2D / D2H, one 2D copy per 64-position page | 33.3 / 33.4 ms | 33.4 / 33.4 ms |

e0be (#285 vs 1799c6e) agrees: save 102.5 → 89.0 ms and load 103.1 → 86.7 ms.

What the numbers say:
- **The gain is the kept allocation; the overlap measured ~0 on bella.**
  - Save and load are 12–17 % faster than #285.
  - #285's own serial loop with its buffer kept is as fast: load 84.2 vs 83.9 ms. For save it is faster, 83.4 vs
    88.8 ms, and lower in each of the 3 reps.
  - So double-buffering bought nothing here.
  - What the kept allocation saves is ~17 ms a call, the gap between #285 and the kept serial loop.
- **"The ~11 GB/s host copy is the limit" was wrong** (shady's MUST 3). The kept serial loop runs the host copy and
  the DMA one after the other in 84 ms. The DMA alone is 33 ms. So the host copy in 64 MiB rounds takes ≤ ~51 ms
  (~18 GB/s; DERIVED). The bare host copy in this PR's 16 MiB rounds takes 78 ms (12 GB/s; MEASURED).
- **The same memcpy is slower in 16 MiB pieces than in 64 MiB ones.** bella's glibc switches memcpy to
  non-temporal stores at 20 MiB (`x86_non_temporal_threshold` 0x1400000, from `ld.so --list-tunables`).
  - #285's 64 MiB copies are over that threshold.
  - This PR's 16 MiB rounds are under it: ordinary stores, which read each destination line first.
  - So the overlap hides the DMA behind a copy that got ~1.5× slower.
  - **MEASURED to be the cause (job 1201-172029-5aed).** That job ran memcpy in 4–64 MiB pieces of a 0.875 GiB
    image, then the bandwidth bench, at glibc's default threshold and lowered to 4 MiB (`GLIBC_TUNABLES`). It ran
    2 reps of each, alternating, as normal jobs (not timing). Medians:

    | 0.94 GB, 5aed | default (20 MiB) | 4 MiB |
    |---|---|---|
    | memcpy RAM → buffer, 16 / 19 MiB pieces | 76.9 / 77.7 ms | 49.3 / 48.8 ms |
    | memcpy RAM → buffer, 20 / 64 MiB pieces | 48.6 / 48.6 ms | 49.3 / 49.4 ms |
    | memcpy buffer → RAM, 16 / 19 MiB pieces | 85.4 / 87.1 ms | 34.0 / 36.4 ms |
    | memcpy buffer → RAM, 20 MiB pieces | 38.7 ms | 36.8 ms |
    | `load()` from RAM, staged (this PR) | 85.2 ms | **58.9 ms** |
    | `save()` to RAM, staged (this PR) | 88.2 ms | **55.9 ms** |
    | `load()` / `save()`, #285's serial loop kept | 85.6 / 84.2 ms | 83.3 / 82.4 ms |

    - The step is exactly at 20 MiB.
    - With non-temporal copies, the double-buffered path is 31–37 % faster than at the default threshold and
      29–32 % faster than the serial loop: the overlap works once the host copy is not the slow one.
    - The serial loop doesn't move because its 64 MiB copies were non-temporal already.
  - Follow-up (not in this PR; the foreman's call): rounds of ≥ 20 MiB, or a non-temporal copy of our own (glibc's
    threshold depends on the CPU's cache sizes, so a pod's differs). ESTIMATED: ~85 → ~59 ms a 0.94 GB restore on
    bella.
- **Effect on a switch, ESTIMATED:**
  - Per call, this PR saves ~17 ms on a 0.94 GB restore and ~12 ms on a save.
  - B3a's gpt-oss restore is 0.84–0.98 GB, so a switch saves about 15–30 ms, against #285's 5.05 s B3a switch p50.
    Most of that p50 is the 1,110 new tokens' prefill.
  - On a pod, where the allocation was 61.8 ms MEASURED, it is ~100+ ms (ESTIMATED; not measured: no pod spend).
  - The switch − stay pairs (below) measure it at B3a's delta. The ~0.3 % expected here is below what 9 pairs
    resolve, so the gate is md5 equal and no regression, not a delta.

## The switch − stay pairs (bella, `--timing bella`): MEASURED
- **Method.** `pairs-switch.sh` (md5 e1d48a08, `pairs.py` 3baa7b11) on gpt-oss-20b, `serve --ctx 32768 --cache-ram 6G`,
  `AXON_GPU_EXPERTS=auto`. main 9aac868 (#285; `axon-main-9aac868` sha256 6adde0d9) vs this PR's code 055cfdc
  (`axon-055cfdc` aa9eb3dd), servers interleaved m1, stage, stage, m1, m1, stage. Three sessions a round, each
  turn a switch (another session ran last: its KV comes back from the RAM tier, ~19.5–22k positions restored)
  then a stay (the same session again). A pair is one session's switch TTFT minus its stay TTFT in the same round;
  the statistic is the median over 9 pairs a binary at B3a's +1,110 new tokens (plan §4 M1's bella statistic),
  then 6 at +157 (not the bar). Every server starts through a RAM gate (`memgate`: `--cache-ram` + 1.5 GiB free).
  Replies md5-compared across the binaries. All three runs used the same staged dir (`pairs-switch-dfa21ed42fef`),
  argv and binaries (sha256 equal).
- **Results** (median switch − stay; all three runs rc 0, `PAIRS-SWITCH OK`, replies md5 EQUAL across the
  binaries at both deltas, owner idle throughout):

  | job | FOREIGN_GPU (axon-run) | +1,110, n 9: main → this PR | +157, n 6: main → this PR |
  |---|---|---|---|
  | 1201-184951-62d7 | TAINTED: max 25 %, mean 6.0 % (zen-bin 16 %, Xorg 9 %) | 0.1354 → 0.0856 s | 0.2339 → 0.1774 s |
  | 1202-063213-6168 | TAINTED: max 26 %, mean 5.8 % (Xorg) | 0.1958 → 0.1099 s | 0.2253 → 0.1986 s |
  | **1202-093901-b8ee** | flagged max 32 %, mean 3.1 %; **accepted by the foreman as the clean run** (below) | **0.1023 → 0.0520 s** | **0.2238 → 0.1689 s** |

  - b8ee's p50s (27 switches / 9 stays a binary at +1,110): switch 5.0066 → 4.9463 s, stay 4.8885 → 4.8313 s.
- **Why b8ee counts.** Its axon-run verdict is TAINTED only because of the end-of-job tally's max (32 %, Xorg).
  - The bar's section (+1,110) ran 05:29:00–06:00:28; every in-run 30 s FOREIGN_GPU window had max ≤ 24 % (the
    highest, 24 %, at 05:38:03; mean 3.1 % over the job's 505 samples, under the 5 % line).
  - The job's own pmon check: "0 foreign samples over 25 % of 1142".
  - The only reading over 25 % is the daemon's at 06:16:16, the job's exit second: after the +157 section's last
    turn and 16 min after the bar's section ended.
  - The foreman's decision (12-03): b8ee is the bar's clean run.
- **What it says.** This PR's switch − stay is lower than main's in all three runs at both deltas (by 50, 86 and
  50 ms at +1,110; 55–56 and 27 ms at +157): no regression, the direction the ESTIMATE predicted. The size is not
  resolved: the per-pair spread is ~0.7 s at +1,110 (min −0.51, max +0.25 s), and ~50 ms is above the 15–30 ms
  ESTIMATED; read it as "not slower", not as a measured gain.

## Not built: the bigger half
- Design: give the one cache's tier page-locked page slots, as the GPU pool's tier already has (an arena of
  `HostAllocator` slabs). A restore would then copy each page straight from its slot to the cache rows with no host
  copy, at the link's rate (the 28 GB/s above, ~34 ms for the 0.94 GB).
- It needs a `KvIo` entry that takes page slots, through kvsave → moe → `CudaQwen2` → `Rows::page`.
- The case for it is stronger than the old text said. The host copy is ~51–78 ms of an ~84 ms restore, and on a
  dual-channel laptop it competes with the DMA for memory bandwidth. Pages already in pinned slots need no host copy
  at all.
- Cost: the tier's whole size becomes page-locked. With gpt-oss's CPU experts read in place, that shrinks the page
  cache holding them (#286 item 3). No bits change.
- The fenced buffer here (pointer, event, busy and lent flags, drop records) is the primitive the arena slots would
  want. Generalize it then.
- The foreman's call; the switch − stay pairs are in (above).
