# 2026-12-03: /slots and /metrics show the pool as soon as `start` returns

## What changed
- `engine()` (src/serve.rs) now calls `Batch::publish()` once before `ready.send(Ok(..))`. The loop's per-turn publish
  is unchanged.
- `Opts::ready_hold` (and `EngineOpts::ready_hold`) is a test hook. The engine sleeps that long after it says it's
  ready, before its loop's first turn. The CLI leaves it at `None`.
- New test `serve::tests::serve_slots_at_start`. `serve_explicit_parallel_refused_when_short` now checks that /slots
  shows exactly the planned slots (the banner's "N requests at once"), not anything in 1..256.

## Why
#292's full-rel gate 0fb5 (bella, `--test-threads 6`) failed `serve_moe_pool_before_experts` at tests.rs:7844:
`pool_of == None` against `Some((4, 1574))`, with "9907535872 B free". The server's placement line was "4 of 24
expert layers resident (1.59 GiB)".

**The proof is by elimination, from the code.** `pool_of` is `None` only for 1 slot and no `pages_total`. That's
`slots_json` with `Metrics::slots` still at its default: an empty pool, shown as one `SlotState::default()`, and no
pages. Each other way to get there is ruled out:
- `start` returned `Ok`: `server_with` didn't panic with "start the server". With `--parallel` set, a pool that
  can't be made refuses to start, and so does a slot view that fails (`engine()`). So does a plan with fewer slots
  than asked (`parallel_refusal`). So the batch existed.
- The placement line ("4 of 24 expert layers resident", where auto would place about 18 without the pool's ask)
  shows the ask reached the placement. About 9.2 GiB free, less 1.78 GiB of attention and the pool's 1574 pages ×
  3 MiB = 4.61 GiB, leaves room for exactly those 4 layers (≈ 0.4 GiB each).
- Memory pressure gives a different failure. Fewer pages than asked shows as `Some((4, n))` with a note on stderr
  (not in the log); a pool that doesn't fit is a refusal.

That leaves the order of the engine's start. It sent `ready`, and only then entered its loop, whose first turn
published the pool to `Metrics`. `start` returns as soon as it gets `ready`, and the test asks `/slots` straight
away. A read in between sees the default.

**Hypothesis, not measured:** how the engine thread lost the CPU in that window. Under `--test-threads 6`, five
threads of CPU tests keep bella's cores busy. When the engine's send wakes the waiting test thread, the woken thread
can preempt the engine on its core, and the accept thread can then do the same. GPU tests are serialized within the
test process (`testutil::gpu`'s lock), so no other test was allocating VRAM at the time. The fix doesn't depend on
this story: it removes the window.

Main (c0aeb44) has the same race. #292's diff doesn't touch `src/serve*`.

## How it was verified
- `serve_slots_at_start`: a dense pool (the 0.5B) and a MoE pool (the 4x0.6B, its experts on the CPU) each have 2
  slots over 16 pages, `ready_hold` 500 ms, which makes the window certain instead of rare. Read in the hold:
  `/slots` must show 2 slots and 16 pages, all free (`publish_pool`). `/metrics` must show `axon_slots_free 2` and
  `axon_prefill_lanes 2`, the lanes of 2 slots (`publish_sched`). The default reads 1 and 0.
- Two mutants, each required to fail with its own assertion text (anything else counts as a survivor):
  - `pub`, no `publish()` before ready: fails with `left: (1, (None, None))`.
  - `sched`, `Batch::publish` keeps `publish_pool` and drops `publish_sched`: fails with
    `left: [Some(2.0), Some(0.0)]`. Before the `/metrics` assertion (review S1) this one would have passed.
- `ready_hold` is consulted right after the send, with a comment there: a publish moved between the send and the hold
  would pass the test and bring the race back.
- Gates: see the PR's table.

## What didn't work / wasn't done
- The other suspect was foreign VRAM: the owner was active on bella's desktop. It can make the test fail, but not
  with this signature. Less memory between the test's measurement and the server's placement gives fewer pages
  (`Some((4, n))`) or a refusal. So `serve_moe_pool_before_experts`'s memory arithmetic is left as it is.
- The A/B (job `1203-213435-c038`: main's binary and 6138e8d's, `serve_moe_pool_before_experts` alone, 3 runs each
  unpinned and 3 each pinned to one CPU) was dropped before it ran. The window is microseconds and pinning doesn't
  force the preemption, so 0 failures in 6 would prove nothing. It also had no arm for the fix. The elimination
  above settles the cause, so the run wasn't worth bella's time (review: shady S2, foreman).
