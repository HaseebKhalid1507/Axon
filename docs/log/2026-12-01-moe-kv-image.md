# MoE sessions survive a switch: a cache image for qwen3moe, gpt-oss and deepseek2 (PR #285)

- Date: 2026-12-01. Branch: feat/moe-kv-image. Base: main c3bc90d. Code head c9ab7db. Status: open (gates passed)
- Pick / design: M1 of the multi-session / bigger-models plan (Fable 5.2, 12-01; `specs/multiuser-bigmodels-plan.md`
  §3.3, §4 M1), the roadmap's "MoE into the paged KV, the RAM tier and sharing" item (its RAM-tier half on the one
  cache; the pool is M3a).

## What changed
- `src/kvsave.rs`: `Backend::kv_ident / kv_save / kv_load / kv_shape` dispatch `Inner::Moe`. Before, they fell
  through to `None` / "this backend has no cache image", so a MoE model had no session image: `serve --cache-ram`
  said "KV RAM tier off (no KV page image on this backend)" and `chat --session` saved tokens only.
  `CudaQwen2::kv_ident`'s body moved to `image_ident(c, mla)`, which the MoE net calls with MLA allowed.
- `src/moe.rs`: `KvIo for MoeQwen3`. The image is the GPU half's cache rows (`MoeCache.c`; the rest of a MoE
  cache is per-pass scratch, `MoeBufs` / `MlaBufs`), copied by `CudaQwen2::save_kv / load_kv` as a dense cache's.
  The identity is the GPU half's (its module, architecture, KV type and shape, row bytes) plus:
  - `router`: the router module's numerics tag (moe.cu; for deepseek2 mla.cu, whose `mla_kv_store` writes the
    cache rows themselves);
  - `cpu`: the CPU experts' numerics as built, the fingerprint's `cpu` field (`identity::cpu`: FMA, r8 or per-row);
  - `backend`: "cuda+cpu experts".
  Not the placement: resident layers run the twins, which give the CPU experts' bits (`experts::twin_identity`
  refuses residency where they wouldn't), so an image saved at `--gpu-experts 0` restores at `auto` and back.
- `src/cuda/qwen2/kvio.rs`, `mla.rs`: deepseek2's MLA cache images through the same `Rows` copy: one array of
  latent rows a layer (`nl x rows x krow` f16, the layout `mla_kv` reads), `attn: "mla"` in the identity. Only
  through the MoE net: `CudaQwen2::kv_ident` alone still refuses MLA (#159), because its identity can't name mla.cu.
  The CPU model still has no MLA image.
- A MoE session's model identity now hashes its RoPE tables too (`kv_shape`'s head_dim was 0 for MoE), as every
  dense backend's does.
- `src/serve/tier.rs`, `src/serve/engine.rs`: no change. The one-cache tier (`CacheTier`) is written against the
  image and turns on by itself for a MoE model (which serves one request at a time on one cache).
- `scripts/moe_switch_bench.py`: the session-switch TTFT bench (below).
- Review fix (c9ab7db, the second family's MUST): `model_ident` hashes YaRN's parameters, its (sin, cos)
  multiplier (`rope::mscale`) included. `--yarn-mscale` multiplies every RoPE table without moving a frequency, so
  a session saved under one multiplier was restored as bytes under another: rows RoPE'd with another table, a
  silently wrong continuation. Pre-existing for dense sessions; this PR extended it to MoE. Without YaRN the hash
  is the frequencies' alone, as before (asserted), so no other model's session files change. In the same commit,
  the CPU `Qwen2::kv_ident`'s `class` is `identity::cpu()`, which adds AXON_REPACK (the gap below). Existing CPU
  sessions and YaRN models' sessions are prefilled again once. Tests: `kvsave::tests::model_ident_names_yarn_mscale`
  (the multiplier moves no frequency but moves the identity), `cpu_ident_names_repack`, and
  `chat::tests::session_yarn_mscale_moe` (Qwen3-MOE-4x0.6B saved at `--yarn-mscale 1.05`, opened at 1.2: no
  byte loads, the restore names `rope`, the rows differ, and the reply equals a fresh one; at 1.05 the bytes load).
- `--cache-ram`'s help and docs/serving.md: MoE models have the tier now.

## Why
gpt-oss-20b is the model Synaps ran with on bella. A MoE model serves one request at a time on one cache, so every
request from another session evicts a session's rows, and with no image the next turn re-prefilled everything past
the prefix the sessions share: 19,220 tokens a switch in M0's switch cell, 68–85 s on bella (Results). The bar is
the plan's M1 as amended after this PR's review (`specs/multiuser-bigmodels-plan.md`, M1, "Amended 12-01"); this
log reports against it and doesn't restate it.

## How it was verified
Two code shas, base main c3bc90d. The first gates ran a1ac811's binaries (its release binary is byte-identical to
1db5605's, the code commit: sha256 43d92d50…). The review fix c9ab7db changed the session identity, so the gates
ran again there: targeted, md5 against main, and the full tier. Every job on bella (no pods for M1).

| gate | result | job |
|---|---|---|
| clippy `-D warnings` (lib, tests, bin), rustfmt | clean | local, rustc scripts |
| new tests, GPU, release / debug assertions | 7 passed, 0 failed / 7 passed, 0 failed | 1201-061939-c4fd / -ae69 |
| fast tier, release | 938 passed, 0 failed, 69 ignored | 1201-061941-659d |
| fast tier, debug (CPU) | 956 passed, 0 failed, 69 ignored | 1201-061941-8c65 |
| md5 of `gen`, main vs a1ac811, same host, `-n 64`, 5 prompts | 0 of 60 pairs differ | 1201-061942-909d |
| full tier at a1ac811, debug / release | 956 passed, 0 failed, 69 ignored, both | 1201-062359-964d / -caa0 |
| real Moonlight-16B-A3B Q4_K_M (deepseek2, MLA): `moe_image_models` with `AXON_TEST_DS2`, release, ctx 200 | 1 passed, `DS2 RAN: none -> auto` (21 of 26 expert layers resident) | 1201-083824-ca1d |
| B3a's md5 on gpt-oss-20b at `auto`, main vs a1ac811, 1 round, normal job (its TTFTs tainted, not of record) | md5 equal (`6ccac83d…`); computed p50 19,220 → 1,140 tokens a switch | 1201-085419-0a2a |
| at c9ab7db: the fix's tests and every kvsave / session / MoE-image / cache_ram test, release / debug | 44 passed, 0 failed, 2 ignored / the same | 1201-090921-0c27 / -090926-6fc3 |
| at c9ab7db: md5 of `gen`, main vs c9ab7db (as 909d) | 0 of 60 pairs differ | 1201-091002-505c |
| at c9ab7db: full tier, debug / release | 959 passed, 0 failed, 69 ignored, both (956 + the 3 new tests) | 1201-091003-7029 / -091915-8dea |
| switch cell of record, B3a (bella `--timing`, a1ac811's binaries) | Results below | 1201-074603-ff01 |

The md5 rows: 6 dense models on `--device cuda` (qwen2.5-0.5b, Qwen3-0.6B, Llama-3.2-1B, qwen2.5-1.5b, Qwen2.5-7B,
Qwen3-8B), and gpt-oss-20b, Qwen3-30B-A3B pruned, Qwen3-MOE-4x0.6B at `--gpu-experts 0` and `auto` (17 / 3 / 28
layers resident). The new tests on the real files placed 14 of 24 gpt-oss layers, 3 of 3 and 28 of 28.

New tests:
- `moe::kv_tests::moe_image_{qwen3moe,gptoss,deepseek2}_fixture`: on each synthetic fixture (qwen3moe f16 and q8;
  gpt-oss with windowed layers, sinks, MXFP4; deepseek2 at every option: q_lora, YaRN): a cache fed in odd passes
  and one decoded token by token have the same image, byte for byte (restore == fresh prefill); a cache loaded from
  it, wholly or from a page on (as the tier restores), holds the same bytes and continues bit for bit (the next
  logits and 8 greedy steps); from no experts resident to every layer resident and back, with equal identities; the
  image's row bytes are the layout's (every layer's K and V; MLA's latent rows); a file saved under another
  `router`, `cpu` or GPU `numerics` loads no bytes (`Session::load` refuses, naming the field).
- `moe::kv_tests::moe_image_models`: the same on the real files where they are (Qwen3-30B-A3B pruned: the 30B's
  shapes; Qwen3-MOE-4x0.6B; gpt-oss-20b), from no experts resident to `auto`; Moonlight opt-in (AXON_TEST_DS2: its
  CPU half needs > 8 GB of RAM), run once on bella alone (ca1d).
- `chat::tests::session_continues_moe`: `chat --session` on a MoE `Backend` continues token for token from the
  file, sampled too, and from the tokens under another identity.
- `serve::tests::serve_moe_cache_ram`: three conversations alternating on the one cache (qwen3moe 30B-A3B pruned,
  gpt-oss-20b): every reply equal to the server's without the tier, and only with it are the earlier pages copied
  back.
- `moe::ds2_tests::ds2_cuda_session_image_only_through_moe` (was `..._refused`, #159): the GPU half alone still
  refuses; the MoE backend images MLA.

## Results
**B3a, the M0 board's switch cell, on gpt-oss-20b on bella** (job 1201-074603-ff01, `--timing bella`, a1ac811's
binaries; c9ab7db changes only the session identity). Method: gojo's `scripts/m0/cells.py` and
`scripts/agent_replay.py` (snapshot sha256 03d109a7… / 7f363f38…, whose `describe` equals the pre-registered
`scripts/examples/m0-switch.json` @ feat/m0-baseline-board 20a56c4). Four sessions primed to 23,006 tokens (6,006
shared), then 12 serial round-robin requests, each 2 s after the previous reply, +1,110 tokens, a 128-token reply.
The board's axon arm (AXON_GPU_EXPERTS=auto: 14 of 24 expert layers resident; `--ctx 32768`, `--kv f16`), plus
`--cache-ram 6G` on both binaries (main's banner: "KV RAM tier off (no KV page image on this backend)"). Rounds
alternate base / cand, a fresh engine each. Every round untainted; owner idle throughout; foreign GPU mean 1.8 %
(max 22 %, Xorg).

| | round p50 switch TTFT (s) | median | computed a switch (p50) | reply md5 |
|---|---|---|---|---|
| main c3bc90d | 68.15 / 82.45 / 84.81 | **82.45 s** | 19,220 tokens | `6ccac83d…` |
| #285 | 5.05 / 5.06 / not run | **5.05 s** | 1,140 tokens | `6ccac83d…`, equal in r0 and r1 |

- 16× on the cell the board reads. Base's rounds drift up (68 → 85 s) while cand's hold: bella's RAM and CPU got
  busier during the job, as cand r2's refusal below shows.
- Cand r2 never ran: its server was refused `--cache-ram 6.00 GiB: more than the 4.67 GiB of RAM available beside
  the model`; other jobs held bella's RAM. ff01's md5 line for r2 compares base against nothing.
- What a switch costs now is the new tokens' prefill. In base's own server log the 1,110 more tokens at 23k–26k
  depth cost 4.4–5.2 s (request #7 took 63.0 s against 58.1–58.6 s for #4–#6; each later group of four ~5 s more),
  and cand's whole switch, 1,140 tokens computed, took 4.78–5.24 s. From an empty context gpt-oss prefilled about
  300 tok/s here (23,006 tokens in 75–77 s), not #271's shallow pp512 of 509 tok/s.
- **Switch minus stay** (the amended bella bar: median of paired differences, ≥ 9 pairs): **NOT MEASURED, 0
  pairs.** Both of the job's `moe_switch_bench` servers (157- and 1,110-token deltas) were refused `--cache-ram 6G`
  the same way (5.50 and 5.04 GiB available). It is read at M1's close, with #287 (job 1201-085600-b154).
  ESTIMATED from the restore rate in Follow-ups: 17k–19k positions past the shared prefix, 0.8–0.9 GB at 48 KiB a
  position, at ~3.4 GB/s ≈ 0.25 s.

Earlier mechanics runs (test lane, not timing):
- B3a on the pruned 30B (1201-061929-410c): base computed a median 19,220 tokens a switch, cand 1,140; the board's
  md5 equal.
- The bench on gpt-oss with CPU experts and 3k sessions (1201-060423-7f5f): base switch p50 37.2 s, cand 3.0 s
  (stay 2.2 s, 8 threads, ~70 tok/s), every cand switch restoring 2.2–2.4k tokens; the reply md5s equal.

## What didn't work
- My first switch cell (3 sessions, 157-token deltas) wasn't the board's. B3a (4 sessions, +1,110 a switch) is
  what M0 reads, so it is the cell of record and mine became the split.
- The split didn't run (above): `--cache-ram 6G` needs 6 GiB free beside the model, and the timing job doesn't
  check that before starting a server. b154's script checks `MemAvailable` first and reports NOT RUN instead.
- The floor I wrote before ff01 (≈ 2.2 s for B3a's 1,110 tokens, from #271's pp512 at an empty context) was about
  2× low: at 23k depth those tokens cost 4.4–5.2 s on bella. The same caution holds for a 4090: measure there at
  depth.

## Follow-ups
- (#287 takes this up.) The one-cache restore (`kvio::Rows::load`) allocates and zeroes a 64 MiB pinned buffer per call, then copies
  in rounds: memcpy from the tier's pageable pages, H2D, and a whole-stream wait before the next round. On the pruned 30B a
  ~20k-token restore (≈ 120 MB) took ≈ 35 ms (≈ 3.4 GB/s; bella's pinned H2D is 22–28 GB/s). For gpt-oss's
  ≈ 1 GB at 20k tokens that is ≈ 0.3 s, ESTIMATED. Overlapping rounds needs per-buffer events (`bytes_mut` waits for
  the whole stream); a persistent buffer and no zeroing are the cheap half.
- The CPU `Qwen2::kv_ident` named FMA (`cpu_class`) but not AXON_REPACK, though identity.rs says per-row kernels
  round differently from the r8 repack. Pre-existing; fixed here after all (c9ab7db), with the YaRN gap, since that
  commit changed the identity anyway. The rest of the review's follow-ups are in #286; restore speed is #287.
