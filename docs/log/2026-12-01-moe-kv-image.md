# MoE sessions survive a switch: a cache image for qwen3moe, gpt-oss and deepseek2 (PR #TBD)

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
- `--cache-ram`'s help and docs/serving.md: MoE models have the tier now.

## Why
gpt-oss-20b is the model Synaps ran with on bella. A MoE model serves one request at a time on one cache, so every
request from another session evicts a session's rows, and with no image the next turn re-prefilled everything past
the prefix the sessions share: about 19k tokens of a 25k session, ESTIMATED 38 s at bella's ~500 tok/s (the plan's
U2 row). The plan's M1 bar: gpt-oss-20b on bella, 25k sessions alternating, switch TTFT p50 <= 0.5 s; the
roadmap's: an evicted 25k MoE session resumes in under 0.5 s on a 4090, md5 equal to solo.

## How it was verified
Gates and job ids: the PR's table (pending at opening).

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
Pending (bella's clean window). Method: `scripts/moe_switch_bench.py`, gpt-oss-20b-MXFP4, `--ctx 32768`,
AXON_GPU_EXPERTS=auto, AXON_THREADS=16, `--cache-ram 6G` on both binaries (main's banner: tier off on a MoE).
Three sessions of ~25k tokens sharing a 6,006-token prefix, primed once; then three rounds round-robin, each turn
the session's history + 157 new tokens and a 32-token greedy reply, streamed. Every turn after priming is a switch.
In the last round each switch is followed by a stay turn of the same session: the delta's own prefill, so switch -
stay is the switch's own cost. Two rounds, interleaved (base cand / cand base). md5 of every session's replies must
be equal across binaries (restore == re-prefill, end to end).

## What didn't work
Nothing yet.

## Follow-ups
- The CPU `Qwen2::kv_ident` names FMA (`cpu_class`) but not AXON_REPACK, though identity.rs says per-row kernels
  round differently from the r8 repack: a CPU session saved under AXON_REPACK=0 would restore as bytes under the
  default. Pre-existing; not changed here (it would move every CPU session file to a re-prefill once).
