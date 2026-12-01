# Cache images: kept, double-buffered pinned staging (PR #287)

- Date: 2026-12-01. Branch: feat/kv-restore-staging. Base: main 9aac868 (#285 merged). Code commit c0f37a7 (the same
  code as 1799c6e, which was stacked on #285's f304c48). Status: draft.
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
  - A half is lent as a `StageBuf`, a `HostBuf` that frees nothing, and only after its event has fired. Dropping a
    `StageBuf` with copies enqueued records the event, so an error between the enqueue and the record can't leave
    the half unfenced. If the record fails, it waits for the stream.
  - A half is allocated (zeroed) on first use and reallocated when a round needs more. `Gpu::drop` frees both
    before the stream.
  - It lives on the `Gpu`, not the net, because a `RefCell<Staging<'g>>` in `CudaQwen2` would make the net
    invariant over `'g`, and existing tests rely on its covariance.
- `src/cuda/qwen2/kvio.rs`: rounds of 16 MiB (at least one page) alternate between the halves.
  - `load`: the host fills one half with round k while round k−1's host-to-device copies run from the other. It
    returns once the bytes have landed, on errors too.
  - `save`: round k's device-to-host copies run while the host writes out round k−1's half. Nothing is in flight
    when it returns.
- Kept memory: 2 × 16 MiB page-locked per `Gpu` once an image has been saved or restored (more if one 64-position
  page is bigger than a half).
- No bits change: the same bytes move to the same rows, and no kernel, layout or identity changes.

## Verification
- New test, `kvio::tests::staging_kept_across_calls`. It runs three shapes, then the first one again:
  - gpt-oss's 48 KiB a position, at 7 and at 8 rounds, so either half runs last;
  - 24 MiB pages, larger than a half, so the halves grow.

  Each image equals the one made through a fresh staging, and each load puts back exactly its rows. A source that
  ends early errors and leaves nothing in flight, and the next load through the same staging is whole. A half is
  lent to one caller at a time.
- `rows_round_trip_multi_round` now runs 5 rounds (was 2). Every save/restore test in kvsave, the chat sessions,
  the MoE image and the tier goes through the new path.
- Targeted run at 1799c6e (the code of c0f37a7) passed: kvio, kvsave, the MoE image, sessions, cache_ram, the slot
  view and paged kvsave, 49 passed and 0 failed both ways. Release was job 1201-094349-838a and debug assertions
  1201-094350-a657. Clippy `-D warnings` and rustfmt were clean.
- The gates at the PR head (fast tier, md5 against main, and anything else `axon-mergeready` asks for) are listed
  in the PR body with their job ids.

## Results: bandwidth (bella, MEASURED)
Job 1201-094809-e0be ran a normal job, not timing. It used `kvio::tests::bandwidth --ignored` at
`AXON_BW_CTX=16384`: 56 arrays of 1 KiB rows, 0.875 GiB (0.94 GB), about one gpt-oss-20b restore of ~18.7k
positions. #285's test binary (a1ac811) and this branch's (1799c6e) ran alternately, 3 reps each. The table gives
medians over reps. Host: RTX 5070 Ti Laptop GPU, driver 620.70.06, P4 at the start. 17 of 205 pmon samples showed
foreign load over 25 % SM (Xorg, zen-bin).

| path (0.94 GB) | #285 | this PR |
|---|---|---|
| `save()` to RAM, staged (the product path) | 102.5 ms, 9.17 GB/s | 89.0 ms, **10.56 GB/s** |
| `load()` from RAM, staged (the product path) | 103.1 ms, 9.12 GB/s | 86.7 ms, **10.84 GB/s** |
| `load()` from 64-position pages (the tier's reader) | — | 86.6 ms, 10.84 GB/s |
| `save()` / `load()` with a fresh staging each call | — | 98.0 / 102.5 ms, 9.58 / 9.17 GB/s |
| raw H2D, one 2D copy per 64-position page | 33.5 ms, 28.0 GB/s | 33.5 ms, 28.0 GB/s |
| raw D2H, the same | 33.7 ms, 27.9 GB/s | 33.6 ms, 28.0 GB/s |

- Save and load are 15–19 % faster (9.17 → 10.56 and 9.12 → 10.84 GB/s). The fresh-staging line, which is this
  code allocating its halves each call, is as slow as #285's load (102.5 vs 103.1 ms). So the gain is the kept
  allocation (~16 ms a call), not the overlap.
- **The limit is the staging copy, not the link.** The link moves the same bytes in 33.5 ms (28 GB/s raw H2D). A
  staged load takes 86.7 ms with the DMA running behind the host copy, so what remains is the host-side copy from
  pageable memory into the pinned half: one thread, about 11 GB/s. That is DERIVED from the two lines above, not
  timed on its own. More overlap can't beat that copy. Removing it needs the bigger half below.
- Effect on a switch, ESTIMATED: B3a's gpt-oss restore is 17–20k positions × 48 KiB (0.84–0.98 GB). That was
  ~92–107 ms of copying at #285's rate and is ~77–90 ms at this PR's, about 15–17 ms less a switch, against #285's
  5.05 s B3a switch p50. Most of that p50 is the 1,110 new tokens' prefill. The switch − stay pairs (job
  1201-161742-a134's replacement, tonight's `--timing bella` window) measure it at B3a's delta.

## Not built: the bigger half
- Design: give the one cache's tier page-locked page slots, as the GPU pool's tier already has (an arena of
  `HostAllocator` slabs). A restore would then copy each page straight from its slot to the cache rows with no host
  copy, at the link's rate (the 28 GB/s above, ~34 ms for the 0.94 GB).
- It needs a `KvIo` entry that takes page slots, through kvsave → moe → `CudaQwen2` → `Rows::page`.
- Cost: the tier's whole size becomes page-locked. With gpt-oss's CPU experts read in place, that shrinks the page
  cache holding them (#286 item 3). No bits change.
- Waiting on the foreman's call after the switch − stay pairs.
