# MoE sessions survive a switch: a cache image for qwen3moe, gpt-oss and deepseek2 (PR #285)

- Date: 2026-12-01. Branch: feat/moe-kv-image. Base: main c3bc90d. Status: open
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
the prefix the sessions share: about 19k tokens of a 25k session, ESTIMATED 38 s at bella's ~500 tok/s (the plan's
U2 row). The plan's M1 bar: gpt-oss-20b on bella, 25k sessions alternating, switch TTFT p50 <= 0.5 s; the
roadmap's: an evicted 25k MoE session resumes in under 0.5 s on a 4090, md5 equal to solo.

## How it was verified
Binaries from a1ac811 (its release binary is byte-identical to 1db5605's, the code commit: sha256 43d92d50…); base
main c3bc90d. Every job on bella (no pods for M1).

| gate | result | job |
|---|---|---|
| clippy `-D warnings` (lib, tests, bin), rustfmt | clean | local, rustc scripts |
| new tests, GPU, release / debug assertions | 7 passed, 0 failed / 7 passed, 0 failed | 1201-061939-c4fd / -ae69 |
| fast tier, release | 938 passed, 0 failed, 69 ignored | 1201-061941-659d |
| fast tier, debug (CPU) | 956 passed, 0 failed, 69 ignored | 1201-061941-8c65 |
| md5 of `gen`, main vs a1ac811, same host, `-n 64`, 5 prompts | 0 of 60 pairs differ | 1201-061942-909d |
| full tier, debug / release | pending at this commit | 1201-062359-964d / -caa0 |
| switch cells of record (bella `--timing`) | pending (the clean-GPU guard) | 1201-074603-ff01 |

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
  CPU half needs > 8 GB of RAM, a pod).
- `chat::tests::session_continues_moe`: `chat --session` on a MoE `Backend` continues token for token from the
  file, sampled too, and from the tokens under another identity.
- `serve::tests::serve_moe_cache_ram`: three conversations alternating on the one cache (qwen3moe 30B-A3B pruned,
  gpt-oss-20b): every reply equal to the server's without the tier, and only with it are the earlier pages copied
  back.
- `moe::ds2_tests::ds2_cuda_session_image_only_through_moe` (was `..._refused`, #159): the GPU half alone still
  refuses; the MoE backend images MLA.

## Results
Pending: job 1201-074603-ff01 (bella `--timing`), waiting for a quiet GPU. Method:
1. **The M0 board's own switch cell (B3a)**, by its runner: gojo's `scripts/m0/cells.py` and `scripts/agent_replay.py`
   (snapshot sha256 03d109a7… / 7f363f38…, whose `describe` equals the pre-registered `scripts/examples/m0-switch.json`
   @ feat/m0-baseline-board 20a56c4). Four sessions primed to 23,006 tokens (6,006 shared), then 12 serial
   round-robin requests, each 2 s after the previous reply, +1,110 tokens, a 128-token reply. The board's axon arm
   (AXON_GPU_EXPERTS=auto, `--ctx 32768`, `--kv f16`), plus `--cache-ram 6G` on both binaries. 3 rounds each, order
   alternating; the board's switch TTFT p50 and its reply md5 per round.
2. **The split** (`scripts/moe_switch_bench.py`, cand): three ~25k sessions; in the last round a stay turn after
   each switch, so switch - stay is the switch's own cost. At 157-token deltas (2 rounds) and at B3a's 1,110 (1).

Read the numbers against this floor. B3a adds 1,110 tokens a switch, and gpt-oss-20b prefills at pp512 ≈ 509 tok/s
on bella at `auto`, ctx 32k (#271's log), so B3a's switch TTFT is ≈ 2.2 s or more even with an instant restore.
The plan's "switch TTFT p50 ≤ 0.5 s" is reachable on B3a only once gpt-oss prefills at ≥ ~2.5k tok/s. M1 owns
switch - stay.

Mechanics runs so far (test lane, not timing):
- B3a on the pruned 30B (1201-061929-410c): base computed a median 19,220 tokens a switch, cand 1,140; the board's
  md5 equal.
- The bench on gpt-oss with CPU experts and 3k sessions (1201-060423-7f5f): base switch p50 37.2 s, cand 3.0 s
  (stay 2.2 s, 8 threads, ~70 tok/s), every cand switch restoring 2.2–2.4k tokens; the reply md5s equal.

## What didn't work
- My first switch cell (3 sessions, 157-token deltas) wasn't the board's. B3a (4 sessions, +1,110 a switch) is
  what M0 reads, so it is the cell of record and mine became the split.

## Follow-ups
- (#287 takes this up.) The one-cache restore (`kvio::Rows::load`) allocates and zeroes a 64 MiB pinned buffer per call, then copies
  in rounds: memcpy from the tier's pageable pages, H2D, and a whole-stream wait before the next round. On the pruned 30B a
  ~20k-token restore (≈ 120 MB) took ≈ 35 ms (≈ 3.4 GB/s; bella's pinned H2D is 22–28 GB/s). For gpt-oss's
  ≈ 1 GB at 20k tokens that is ≈ 0.3 s, ESTIMATED. Overlapping rounds needs per-buffer events (`bytes_mut` waits for
  the whole stream); a persistent buffer and no zeroing are the cheap half.
- The CPU `Qwen2::kv_ident` named FMA (`cpu_class`) but not AXON_REPACK, though identity.rs says per-row kernels
  round differently from the r8 repack. Pre-existing; fixed here after all (c9ab7db), with the YaRN gap, since that
  commit changed the identity anyway. The rest of the review's follow-ups are in #286; restore speed is #287.
