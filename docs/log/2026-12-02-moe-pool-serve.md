# `serve --parallel N` for qwen3moe and gpt-oss, opt-in (M3a PR B)

- Date: 2026-12-02. Branch: feat/moe-pool-serve. Base: main b47ca8a (#288, PR A, merged). Status: draft PR; gates
  queued (below).
- Pick / design: M3a of the multi-session / bigger-models plan (`specs/multiuser-bigmodels-plan.md` §M3a), designed
  in `specs/m3a-moe-pool-design.md` §5 PR B and §3.3, with the foreman's decisions (§6.4): the pool only on an
  explicit `--parallel N >= 2`, the default MoE serving byte-for-byte main's path; pages default = one context
  shared by the slots; the pool tier in this PR with no regression for `--parallel N --cache-ram X`; deepseek2 still
  refused before placement; sharing off on a MoE pool until M3b, no env gate. PR C measures (the bars are its).

## What changed
- `src/lm.rs`: `Placing.pool: Option<PoolAsk>`, `PoolAsk { slots, pages: Option<usize> }`. `pages_at(ctx)`: the
  pages asked for, by default one context's (`ctx / 64` rounded up: the KV one cache of the context holds), at most
  a page for every position of every slot. `Backend::moe` passes it to `MoeQwen3::new_placed`.
- `src/moe.rs`: `new_placed` (`new_with` is `new_placed(.., None)`, tests only now); `new_inner` and
  `place_resident` take the ask. With an ask the placement's probe is the pool serve makes instead of one cache:
  `pool_with(slots, ctx, Some(pages_at(ctx)))`, a bare slot view (`slot_view_bare`), the pool's MoE scratch
  (`moe_bufs(pass_max)`) and the view's (`moe_bufs(1)`), all held while the free memory is read; then less their
  resident experts' buffers (`ResBufs` at both sizes) and the graphs serve plans for (`SERVE_GRAPH_BYTES`), then
  `RESIDENT_HEADROOM` and the staging as before. Measured, not modelled, as the one cache was. Without an ask:
  unchanged. `pool_scratch_bytes(ctx)` models the MoE scratch for serve's plan.
- `src/cuda/qwen2/slots.rs`: `SERVE_GRAPH_BYTES` (the `(MAX_GRAPHS + 6) * GRAPH_BYTES` `serve_paged_bytes`
  already reserved), named so the placement can set it aside. Nothing else there (#289's items are another PR's).
- `src/cuda/qwen2/moe.rs`: `moe_pool_scratch_bytes` (`moe_bufs`' sizes, plus `ResBufs` when experts are resident).
- `src/serve.rs`:
  - `moe_parallel_refusal` is `pool_refusal(arch, parallel, parallel_set, device, paged)`. It refuses an explicit
    `--parallel N` (N > 1) before the placement where a MoE model has no pool: deepseek2 (MLA, M9b), `--device
    cpu`, `AXON_PAGED_KV=0`. qwen3moe and gpt-oss on the GPU, paged, pass. (Deviation: the design's took only the
    architecture and refused only deepseek2; the CPU and the unpaged case would then have been refused only after
    the model loaded, by the generic check, with words about one GPU; main refused them before loading.)
  - `pool_ask(..)`: `Some(PoolAsk { slots: N, pages: kv_pages })` exactly where `pool_refusal` lets an explicit
    `--parallel N` through; `kv_pages` is `Opts::kv_pages`, else `AXON_KV_PAGES`. Into `Placing.pool`.
  - `Opts::gpu_experts` and `--gpu-experts N|auto` (None: `AXON_GPU_EXPERTS`, as before), into `Placing`.
  - The after-load check admits `Inner::Moe` with an ask. The plan's MoE arm: `moe_paged_plan` is
    `paged_plan_with(ctx, ..)` over `serve_paged_bytes` of the GPU half plus `pool_scratch_bytes`, then `cap_pages`
    at `ask.pages_at(ctx)` (without the cap the pool would take the headroom the placement left for the driver).
    The cap is at most the context the model was placed for. No plan: refused at start with the pool's size and
    the free memory (a MoE pool is paged only, so there are no reserved slots to fall back to). `cap_pages` is
    also what the dense `kv_pages` arm did inline (the same arithmetic).
  - Shared prefix pages are off on a MoE pool whatever asked (`set_share(false)`), with a start line
    (`moe_share_line`; under `--quiet` too when `AXON_SHARE_KV=1` asked).
  - The banner: the placement (`describe`: attention on the GPU, how many expert layers resident) and `N slots over
    P KV pages x 64 = T tokens (G GiB; ...)`. The context note a MoE model's placement gives (`why`) is said for a
    pool too.
- `src/cli.rs`: `serve --gpu-experts`, `--parallel`'s MoE rule, `AXON_KV_PAGES` in the environment list,
  `--cache-ram`'s one-cache case. README, `docs/serving.md`, `docs/usage.md`, `docs/START-HERE.md`.
- Not changed: `src/serve/engine.rs` (it names `<Backend as BatchLm>::Pool` only), the tier (PR A's delegation
  serves `--cache-ram` on a MoE pool), any `.cu` file.

## Tests (new)
Models: Qwen3-MOE-4x0.6B (coherent text), the pruned Qwen3-30B-A3B (the 30B's shapes) and gpt-oss-20b (window 128,
MXFP4, harmony), where present (bella has all three). Placements: all experts on the CPU, 2 layers resident, `auto`.
1. `serve_moe_batched_matches_solo`: per model, the default server (one request at a time: main's path; asserted:
   no pool) gives `batch_bodies` (10 chat requests: greedy and seeded sampling, penalties, top_k 0 / 20 / 256)
   alone; then a `--parallel 4` pool at each placement, with drafting, runs `batched_vs_solo` (each alone, all at
   once, staggered 60 ms so the first hands over to the batch mid-reply). Every reply == the default server's.
   The pool's pages: one context's (2048 / 64 = 32), asserted from /slots.
2. `serve_moe_paged_pressure`: `serve_paged_pressure`'s body (now `paged_pressure_case`) on the 4x0.6B with 2
   layers resident: 40 pages, `kv_grow` 0, 6 counting completions growing past the pool side by side: preempted
   > 0, every reply == alone, no page leak.
3. `serve_moe_cache_ram` gains the pool arm (`--parallel 2`, 12 pages) on the pruned 30B and gpt-oss-20b.
4. `pool_refusal_predicate` (replaces `moe_parallel_refusal_predicate`), `pool_ask_only_when_asked`,
   `moe_plan_capped_at_the_ask` (unit); `moe_place_reserves_the_pool` (GPU, real models at ctx 32768: an ask of
   half the free memory places at most auto's layers and its pool fits beside them, fewer layers where the pool
   wouldn't fit after auto's; one context's pages within two layers of one cache's, its pool fits);
   `serve_moe_pool_before_experts` (gpt-oss at auto with a pool of half the free memory starts with every page).
5. `serve_moe_tool_calls_batched`: on the 4x0.6B a named tool_choice opens each reply inside a Hermes call, so
   every argument token is drawn under the grammar's mask (`RowHead::Sample.mask` on MoE rows), greedy and sampled,
   sent together with a plain request; on gpt-oss (harmony: its calls aren't masked, the design's wording assumed
   they were) the weather call beside a plain request. Each reply == the one-request server's; calls were made.
   (Deviation: the design named `serve_gptoss_tool_calls` at `--parallel 2`; that test's requests run one at a
   time, so a pool would serve each alone on the view path and test no batch.)

Mutants (release harness of the code sha with one change each; each must make its test fail):
- `row`: `BatchLm::step for MoeQwen3` gives a batched step's row 1 row 0's token -> `serve_moe_batched_matches_solo`.
- `ask`: serve places the experts without the pool's ask (`pool: None`) -> `serve_moe_pool_before_experts`.

## How it was verified
All jobs on bella (RTX 5070 Ti Laptop, sm_120), normal (non-timing) jobs; no pods. The table is in the PR body
(job ids) and filled in here when the gates finish.

## Not done here / open
- Throughput, TTFT and the anatomy are PR C's (the bars; `AXON_SERVE_TRACE`, `AXON_MOE_PROFILE`).
- Sharing on a MoE pool, `--kv-reserve`, the pool as the MoE default: M3b.
- `GRAPH_BYTES` was measured on dense step graphs; a resident MoE step has about twice the nodes. The placement
  reserves `SERVE_GRAPH_BYTES` as measured for dense; a capture that runs out falls back to kernels (same bits).
  PR C should read `pool_graph_bytes` on a MoE pool.
