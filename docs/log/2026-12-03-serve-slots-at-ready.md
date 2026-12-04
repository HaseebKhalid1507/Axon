# 2026-12-03: /slots shows the pool as soon as `start` returns

## What changed
- `engine()` (src/serve.rs) now calls `Batch::publish()` once before `ready.send(Ok(..))`. The loop's per-turn publish
  is unchanged.
- `Opts::ready_hold` (and `EngineOpts::ready_hold`) is a test hook. The engine sleeps that long after it says it's
  ready, before its loop's first turn. The CLI leaves it at `None`.
- New test `serve::tests::serve_slots_at_start`.

## Why
#292's full-rel gate 0fb5 (bella, `--test-threads 6`) failed `serve_moe_pool_before_experts` at tests.rs:7844:
`pool_of == None` against `Some((4, 1574))`, with "9907535872 B free". The server's placement line was "4 of 24
expert layers resident (1.59 GiB)".

Two things made it look like a memory problem, and neither was:
- **The placement shows the pool was budgeted.** About 9.2 GiB free, less 1.78 GiB of attention, less the pool's
  1574 pages × 3 MiB = 4.61 GiB, leaves room for exactly the 4 resident layers it placed (≈ 0.4 GiB each).
- **`None` means 1 slot and no `pages_total`.** That's what `/slots` renders before anything was published. A pool
  that didn't fit would look different. With `--parallel` set, every pool failure refuses to start (`start` returns
  `Err`, and `server_with` panics with "start the server"). Fewer pages than asked would give `Some((4, n))`, with
  a note on stderr that isn't in the log.

The cause was the order of the engine's start. It sent `ready`, and only then entered its loop, whose first turn
published the pool to `Metrics`. `start` returns as soon as it gets `ready`, and the test asks `/slots` straight away.
If the engine thread loses the CPU between the send and its first turn, `/slots` reads `Metrics::slots` while it's
still the default: an empty pool, shown as one `SlotState::default()`, and no pages.

Under `--test-threads 6`, five threads of CPU tests keep bella's cores busy. When the engine's send wakes the
waiting test thread, the woken thread can preempt the engine on its core, and the accept thread can then do the
same. GPU tests are serialized within the test process (`testutil::gpu`'s lock), so no other test was allocating
VRAM at the time.

Main (c0aeb44) has the same race. #292's diff doesn't touch `src/serve*`.

## How it was verified
- `serve_slots_at_start`: a dense pool (the 0.5B) and a MoE pool (the 4x0.6B, its experts on the CPU) each have 2
  slots over 16 pages, `ready_hold` 500 ms. `/slots` right after `start` must show 2 slots and 16 pages, all free.
  The hold makes the race certain instead of rare. Without the fix's `publish()` (the mutant), the test fails with
  `left: (1, (None, None))`.
- The A/B on bella (job `1203-213435-c038`, `serve_moe_pool_before_experts` alone): main's binary and 6138e8d's,
  3 runs each unpinned, then 3 each pinned to one CPU (`taskset -c 21`). Results are in the PR.
- Gates: see the PR's table.

## What didn't work / wasn't done
- The other suspect was foreign VRAM: the owner was active on bella's desktop. It can make the test fail, but not
  with this signature. Less memory between the test's measurement and the server's placement gives fewer pages
  (`Some((4, n))`) or a refusal. So `serve_moe_pool_before_experts`'s memory arithmetic is left as it is.
