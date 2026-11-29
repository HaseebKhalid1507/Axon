# FP8 weights end to end (WP-A2): design note

**Status: accepted for CP1** (review shady 7/10 CHANGES on 89d53a9; lead rulings 2026-10-29, final, folded in below and
pre-registered in §6). Plan: `beat-vllm-scope.md` §6 WP-A2; detail:
`fp8-safetensors.md` §1.2, §2, §3.2–3.6, §3.8–3.9, Stage B (the "spec"). Why now: A1 on an H100 came back VALID with
Track A OPEN (#174, job 1029-160204-d540). The FP8 wgmma GEMM ran 482 TMAC/s at gate nb 1024 (4.17× gemmh2; on
e4m3 wgmma accumulation: [§13](#13-sm_89-190-2026-11-04)) and split-K down ran 241 at nb 128. On main: the
safetensors loader (#102) and `--numerics exact|fast` (#173, ADR
[determinism-modes.md](determinism-modes.md)). Labels: CODE (main 452a7d4), MEASURED, ESTIMATED, OPINION.

## 1. Scope
In scope: per-channel e4m3 checkpoints (`RedHatAI/Qwen2.5-{0.5B,7B}-Instruct-FP8-dynamic`, compressed-tensors,
`float-quantized`). Their layout, VERIFIED from the 0.5B header and both configs: each linear is `weight` F8_E4M3
`[out,in]` plus `weight_scale` BF16 `[out,1]`, with `w = fp8·s`. Weights use `strategy channel`, activations
`strategy token, dynamic`, and the config has `ignore ["lm_head"]` and `kv_cache_scheme null`. embed, lm_head, norms
and biases are BF16. The 7B is 8.71 GB in 2 shards; the 0.5B is 0.90 GB.
Out of scope: block-128 and per-tensor scales (Stage C, though the kernels take a scale stride, §3), NVFP4, the Hopper
wgmma kernel (WP-A3: a routing seam only), a fused gate+up FP8 GEMM, split-K, and the CPU Q8_0 fast path.

## 2. Decisions
**D1. Exact mode runs the spec's FP8 → Q8_0-at-load fallback (§3.5). It doesn't refuse.** Reasons:
(a) the default mode must run the file (sm_61/80 too), and #173's exact-vs-fast run (launches moved, bug detectors)
needs a same-file exact net; the graded *reference* is the CPU fp8-ref (§6 B, ruling 2). (b) It adds no kernels: the result is a Q8_0 model run by today's exact kernels, so identities A–L hold
by construction, and the same path serves sm_61/sm_80 and fast mode below sm_89. (c) Its loss becomes a number
(the spec's "fallback vs native") instead of an adjective. GGUF exact bits can't move (D4).
**D2. Activations: e4m3 per TOKEN (ruling 3).** It matches the checkpoint's calibration (`input_activations.strategy
token`), vLLM's `cutlass_scaled_mm`, and A1's single-epilogue kernel (482 TMAC/s, on e4m3 wgmma:
[§13](#13-sm_89-190-2026-11-04)): the scales factor out of K, so no promotion FMA. Mechanism: in a fast FP8 module,
`quant_warp` (14 call sites, unchanged) also stores its 8 values as
f32 (`xf`, masked to `e < n`: the K = 896 tail is half a 256-block); then `quant_f8_tok` (one CTA per token) takes
`amax` over `e < n`, `s = __fdiv_rn(amax, 448)`, `q = cvt.rn.satfinite.e4m3x2.f32(__fdiv_rn(x, s))`, `s == 0 → q = 0`.
**Layout (the A3 seam, fixed now):** `qa` u8 `[nb][K]` at each token's act row (stride `astride`, 16-B aligned: a TMA 2D
box, as gemmh2 maps act today); `das` f32 `[nb]` contiguous, token-major (TMA 1D). If per-128 is ever chosen:
`da` f32 `[K/128][nb]`, MN-major per k-block (DeepGEMM's), next to `das`. **Pre-registered rule:** per-128 groups
replace per-token only if the CPU emulation (D7) shows per-token missing the HF bar (§6 A) and per-128 meeting it;
both are measured on the 0.5B before any GPU kernel. A per-128 GEMM on Hopper (promotion FMA) is then A3's to time.
**D3. The head and embedding are converted to Q8_0 at upload,** from the loader's F16 copy of the BF16 (spec §3.8).
That needs no new kernel (the Q8_0 GEMV/GEMM/embed exist), the tied 0.5B keeps one copy, and the 7B saves 1.1 GB
of VRAM. The identity records `head=q8`. Both modes share these kernels.
**D4. GGUF bits stay unchanged by construction.** The FP8 kernels sit in a new `fp8.cu`, compiled only into a
`KERNELS_F8` source variant with `-DAXON_F8`, **only for an FP8 checkpoint in `fast` on sm ≥ 89** (ruling 4). Exact
mode (and fast below sm_89) loads the plain module: same text, options and cache key as main, so the Q8_0 fallback
is today's kernels. `act_bytes` grows only in that module's nets; every routing branch keys on `qt == F8_E4M3`.
**D5. GEMM numerics (fast only), A1's form.** 64-row tiles; each output's 4 f32 accumulators carry the whole K
through chained `mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32` (on sm_120+; below sm_120 each step is two f16 mmas,
§13); epilogue `y = (acc·ws[r])·das[t]` (two `fmul.rn`), then
`gm_store` (bias, residual, stride). `-DAXON_F8_PROMOTE` (an FADD into CUDA-core f32 every 128 K) was planned for the
case where the f64 anchor (§3) shows the in-mma accumulation narrower than f32. It was never built: on sm_89 the
cut is inside the instruction, and promotion after every mma still misses (§13).
**D6. GEMV numerics for nb ≤ 16, CUDA cores (fast only).** One warp per row; lane l owns bytes 4l..4l+4 of each
128-byte chunk (coalesced); `acc_l = fma(w, a, acc_l)` over its K/32 values in order (e4m3×e4m3 products are exact
in f32); xor tree (16, 8, 4, 2, 1); `y = (Σ·ws[r])·das[t]`. Weights are read once for all nb tokens. Same operands as
D5, another order: the ADR's fast mode allows it, and decode is graded on its own.
**D7. CPU reference `fp8-ref` = exact dequant, f32 activations, F16 head** (spec §3.6 numerics, not its AVX2
kernel): F8_E4M3 joins the F32/F16 float fallback (CODE `quant.rs:2749`: its order, SIMD == scalar as F16's), the row
scale applied to each dot; weights read in place from the mmap. It is HF F32's twin (validated at KL ≤ 1e-4, §6 A),
the graded gate's reference (§6 B), and exact on the CPU. Emulation (`model::fp8_cpu_qt`, types `F8S_TOK` /
`F8S_G128`; `AXON_FP8_CPU_ACT=f32|e4m3-tok|e4m3-128`): activations round-trip through the Rust twin of D2's quantizer,
the fast path's activation precision in the CPU's order. The fingerprint's `act` names it, and so does an emulating
net's KV identity (`act`, #199), so a session isn't restored as bytes across the variable. Both read it from the net
(`Qwen2::fp8_qt`, the type its matrices were built as, #200), and a CPU/GPU split names its CPU layers' emulation too
(§4). The head stays F16: the
planned `AXON_FP8_CPU_HEAD=f16|q8` (the head through the Q8_0 converter, to split the KL into head vs GEMM, review
SHOULD 3) was never built. Slow prefill (f32 FMA): not a product path.

## 3. Kernels and their references (ruling 5)
Every FP8 kernel has two checks: **bits** against a reference of its own order (tiling, staging, odd K, scale
indexing), and an **independent f64 anchor**: a Rust f64 GEMM of the dequantized values, `E = ws·das·Σ w·a` (exact
e4m3 products, f64 sum), with the pre-registered tolerance **`|y − E| ≤ 2⁻²³·(K/32 + 40)·ws·das·Σ|w·a|`**: f32
recursive summation over ≤ K/32 chained steps plus ≤ 32 in-instruction terms, the tree and two scale roundings, ×2
slack. A narrower in-mma accumulator (Hopper's ~14 bits) fails it at K ≥ 896: that is what it is for. (sm_89's
fails it at K 128 already, §13.)
| kernel (file) | used for | bits reference | anchor shapes |
|---|---|---|---|
| `quant_f8_tok` + `quant_warp` xf (`fp8.cu`, `decode.cu` `#ifdef AXON_F8`) | every F8 matrix's input | Rust twin `quant::quantize_act_f8` (integer RNE, no shared code): 256 codes, ties, satfinite, subnormals, the `n = 896` tail, 10⁶ random rows | `|q·s − x| ≤ s·½ulp_e4m3(x/s)` |
| `gemv_f8` (`fp8.cu`), nb 1..16, D6 | decode `gemv` seam, `bgemm` small | Rust `quant::gemv_f8_ref` (D6's order, `mul_add`) | nb {1,2,3,8,16} × rows {64,128,576,896,4864} × K {128,896,4864} |
| `gemm_f8<BN 64/128>` (`fp8.cu`), nb > 16, D5: K stage 256 B ×3 cp.async, raw rows (stride `cols` B), half stage for odd 128-block counts (K 896 = 7) | `bgemm`, unfused gate/up + `swiglu_quant_b` | `gemm_ref_f8`: one warp per 16×8 tile straight from global, fragment loads **written separately** from `gemm_f8`'s (no shared helper) | nb {17,24,64,65,128,160,520,1024} × rows {64,128,576,1024} × K {128,896,4864}; each token alone and in every n position |
| FP8→Q8_0, F16→Q8_0 converter (`quant.rs`, Rust, in the upload ring workers) | D1 fallback, D3 head | `quantize_q8_0` of the exact f32 dequant; GPU arena read back == CPU bytes | — |
Plus `gemv_f8` at nb 16 vs `gemm_f8` at nb 17 (the same 16 tokens + 1), within 2× the tolerance. (Per-channel only:
block-scaled weights, Stage C, need a per-128 promotion variant, not just other arguments.) Hopper seam: `bgemm`'s F8 branch
is `match f8_route(nb, module) { Gemv, MmaSync, Wgmma }`, `Wgmma` → `MmaSync` until WP-A3 (sm_90 runs `mma.sync`, as f16 mmas since #190, §13).
WP-A3 builds on A1's RS f16 kernel ([`probe_w4a16_t` at `1360c3b`](https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L338-L480),
`cvt.rn.f16x2.e4m3x2` for `a1_dq4`), not on `probe_fp8n128_128x128`, whose SS e4m3 wgmma §13 rules out
([log](../log/2026-10-29-a1-fast-probe.md)). Its limits: K must be a multiple of 256 (no tail: the 0.5B's K 896 loses
128), no bias / residual epilogue (no `gm_store`), and split-K is atomic (arrival order). The RS form also wants the
activations as f16 in smem, not D2's e4m3 `qa`: an exact copy (e4m3 ⊂ f16), 2 bytes per activation where
the SS form moves 1.
Every FP8 launch calls `fast_launched()`; decode graphs count at capture (§6 B says where).

## 4. Routing and identity
| FP8 checkpoint | GPU sm ≥ 89 | GPU sm < 89 | CPU |
|---|---|---|---|
| `--numerics exact` (default) | Q8_0 at load, plain module: `weights=fp8-q8 act=q8 head=q8` | same | `weights=fp8-ref act=f32 head=f16` |
| `--numerics fast` | native, F8 module: `weights=fp8-native act=e4m3-tok head=q8` | fp8-q8, plain module, FAST_NOTE | fp8-ref plus FAST_NOTE |

A CPU/GPU split (`--gpu-layers`) runs the plain module, so it exists in exact mode, and in fast mode only where fast
runs the plain module too (below sm_89, or `AXON_FP8_NATIVE=0`). On sm ≥ 89 a fast split is refused, rc 2: the F8
module runs every layer of a dense model on one GPU (`cuda/qwen2.rs`, #200's fpdiff `f8-split-fast`). Its tuple is
`weights=fp8-q8 (cpu layers fp8-ref) act=q8 head=q8`, and under D7's emulation `act=q8 (cpu layers e4m3-tok-emu)`
(or `e4m3-128-emu`, #200).
The `weights/act/head` fields appear **only for FP8 checkpoints**, so GGUF tuples gain nothing. `axon info` predicts
them per placement as a load would (#196): the CPU's `act` from AXON_FP8_CPU_ACT, fast mode's module from the GPU's
arch and AXON_FP8_NATIVE. A saved session's GPU identity is the module's own hash (`cuda::numerics_tag`, #196), so the
F8 module's sessions and the plain module's never restore into each other as bytes; `weights=fp8-native` in the
kvsave identity says why.
`numerics::fast_kernels(net)` (CODE `numerics.rs:98`) is true only for fp8-native. `NUMERICS_VERSION_FAST` goes 1 → 2
by the ADR's "a fast kernel bumps it": GGUF fast fingerprints change, their bits don't. (2 → 3 with §13's change
below sm_120.) `gpu_refusal` stays for BF16
safetensors and lifts for FP8.

## 5. Files
- `src/safetensors.rs` (+`_tests.rs`): accept exactly this compressed-tensors config, refusing others by name: static
  `input_scale`, strategy tensor/block/group, e5m2, `kv_cache_scheme`, other targets/ignores. `weight_scale` →
  `blk.N.<kind>.scale` as an F32 vector (exact). F8 matrices are read in place. The loader also scans for the NaN
  codes `0x7f/0xff`, refuses `in % 128 != 0`, and checks scale shape and finiteness. FP8 fixtures go into
  `fuzz_gguf.py`'s safetensors mode.
- `src/gguf.rs` (qtype 1100 sizing, scale lookup), `src/quant.rs` (block_info F8 = (1,1), e4m3 decode, twin
  quantizer, converters, `gemv_f8_ref`, float fallback), `src/model.rs` (Weight row scale, D7, check_supported).
- `src/cuda/fp8.cu` (new), `src/cuda/decode.cu` (`quant_warp` xf store), `src/cuda/mod.rs` (`KERNELS_F8`, `-DAXON_F8`, sm ≥ 89),
  `src/cuda/upload.rs` (converting `Src`), `src/cuda/qwen2.rs` (`Mat.ws`, plan: native vs Q8_0 by mode and arch, head,
  `act_bytes`, decode `gemv` seam), `src/cuda/qwen2/batch.rs` (`bgemm` F8 branch, the `ffn_half` unfused path).
- `src/identity.rs`, `src/numerics.rs`, `src/lm.rs` (refusal site), tests in `src/cuda/qwen2/tests.rs` (products)
  and `tests/numerics.rs` (FP8 graded run), plus `testutil::fp8_model()` (skips when absent).
- `scripts/oracle/hf_logits.py` (new: `tf` = §6 A's teacher-forced gate; torch + transformers + safetensors, its own
  exact dequant, `--dtype f32|bf16`), `src/cli.rs` (`AXON_LOGITS_EACH`, ~10 lines). `docs/log/2026-10-xx-fp8-weights.md`, `docs/determinism.md`, README support table.
The hot files (`batch.rs`, `*.cu`, `lm.rs`) get a forum CLAIM at CP1 start.

## 6. Gates (pre-registered; rulings 1, 2, 5, 6)
**A. Accuracy vs HF (binding).** `scripts/oracle/hf_logits.py tf`: 32 windows of natural text
(`tests/fixtures/natural_text.txt`, `numerics_dnll.py`'s windowing), ~200 tokens each, ids from axon's tokenizer given to
every side (`AXON_LOGITS_IDS`). HF runs one forward per window on the exact f32 dequant (**F32**) and on its BF16 cast
(**BF16**, = compressed-tensors' decompress). Per position: KL(P_HF ‖ P_axon) on the partition {axon's top-64, rest}
(a lower bound; both rest masses reported), top-1 (raw), ΔNLL of the next token; means with SE clustered by window.
Arms, each binding and each ≥ 5000 positions: **decode** (`AXON_LOGITS_PREFIX=1`: `gemv_f8`) and **batched**
(`AXON_LOGITS_EACH=1`, new: each position its own batched pass, positions ≥ 16 so `gemm_f8`). **Bars, fp8-native on the
0.5B, against HF BF16 and HF F32 both:** KL mean ≤ 0.01, top-1 ≥ 97 %. **Stop line:** KL mean > 0.02 → stop, report.
**Near ties:** none excused; positions with HF top-2 margin < 0.1 nats are counted in, and listed with their count.
Reported beside, same positions: Q4_K_M 0.5B's own top-1 and KL vs HF (is 97 % reachable?), fp8-q8 (exact), fp8-ref,
the D7 emulations (tok / 128, head f16 / q8), and the 50 greedy picks (diagnostic only). **fp8-ref validation:**
KL(HF F32 ‖ fp8-ref) ≤ 1e-4 (BF16 beside); only then may fp8-ref stand in for the 7B reference, and the 7B gate then
reads "vs HF-F32-equivalent"; a booked pod adds a few-prompt 7B HF spot check.
**B. #173 graded gate, FP8 form (ruling 2).** Reference `r` = CPU fp8-ref; net under test = GPU fp8-native (fast);
floor `f` = CPU fp8-ref with the fast path's precision (e4m3-tok acts, q8 head), so `ac` = KL(f ‖ r) measures the
same precision change the net makes, and `assert_graded`'s mean-KL bound is 2× it (its other bounds unchanged). All
4 arms; fast launches > 0 asserted **per arm**: decode on a fresh net (its graph is captured inside the arm), the
batched arm's 24/160/520 prefixes each through `gemm_f8` (asserted per prefix). The Q8_0 exact model is not this
gate's reference (it carries requant loss); exact-vs-fast stays as the launches-moved/bug-detector run only.
**C. Kernel checks:** §3, release + debug. **D. Exact mode:** the FP8 checkpoint's fp8-q8 net passes the existing
bit-identity tests. **E. md5:** GGUF `gen` main vs branch, exact **and** fast (`axon-podjob md5.sh`). **F.** Loader
acceptance/refusals + fuzz. CP1 = A (0.5B) + B–F on bella, then a draft PR.
**CP2 (7B):** A on the 7B (pod HF BF16, or fp8-ref if validated). Speed on bella: one `--timing bella` job, 7B FP8 fast vs
Q4_K_M interleaved, pp512 / pp2048 / tg128, medians. Full suites, clippy `-D warnings`, rustfmt, CI, sm_89 run of B + C.
B can't run on the 7B (three nets), so it stays on the 0.5B. **H100 decode bar (ruling 6), a kernel-efficiency bar:**
FP8 tg128 ≥ 0.9 × Q4_K_M tg128 × (Q4_K_M bytes/token ÷ FP8 bytes/token), bytes measured (weights read incl. the q8
head, plus KV at 128): ≈ 0.9 × 314 × 4.68/7.68 ≈ **172 tok/s**. It is not a beat-vLLM bar; any such claim needs a
vLLM-FP8 tg128 measured beside it. ESTIMATED on bella: tg ≈ 0.6× Q4_K_M; pp 0.9–1.3× (R2).
**As run at b354543 (10-30):** every gate green: FP8 tests rel + dbg 1030-031016-38fe; release suite 1030-031020-4ccd,
-b637; debug suite 1030-031020-9adf, -dc18. Gatewatch `fp8-b354543` printed two "FAIL" rows, 1030-031020-32b9 and
-1a98: those are the `--shard 2` group ids, not jobs (a gatewatch bug); all 5 real jobs passed.
**Review fixes at c085988 (shady, 10-30):** scale dtype checked (F32 after conversion; F64 / integer / F8 refused by
name) and a 0-dim F8 linear refused, not indexed. Loader-only, so no md5 or graded rerun (no kernel or GGUF path
touched). Gate: `safetensors::` + `quant::fp8::` on release and debug, bella, 1030-092525-e89c (pending; gatewatch
`fp8-c085988-loader`); the new tests passed locally on the release binary; clippy `-D warnings` and rustfmt clean.

## 7. Pods (I stage and rehearse on bella; you book)
4090 (sm_89), one session of about 45 min ≈ **$0.67**: (1)+(4) on the 0.5B, then the 7B HF BF16 reference (15 GB
in BF16: too much RAM for bella under the 8 GB rule). If avante (sm_89) is back up, it runs (1)+(4) for $0.
H100, about 20 min ≈ **$1.33**: tg128 7B FP8 vs Q4_K_M (+ vLLM-FP8 tg128 if a beat-vLLM claim is wanted). Total ≈ $2.0 of the $7.50. Models go in the kit by explicit copy (ruling 7).
If fp8-ref passes its 1e-4 validation, the 7B fp8-ref on bella's CPU is the 7B reference (≈ 7 GB file-backed + 2.2 GB anon).

## 8. Risks
- R1: settled by ruling 2 (§6 B): the floor is the same precision change emulated on the CPU, the reference the true
  model. Residual risk: the GPU's reorder noise on top of the floor exceeds 2× it; then I report, not loosen.
- R2: GeForce `mma` e4m3 with f32 accumulate is half the int8 rate (4090 sheet 330 vs 660 TOPS; ESTIMATED the same
  on sm_120). r17 found the GEMM MIO-bound, so this may not bind. pp might not beat Q4_K_M on bella.
- R3: mma semantics misread (operand order, fragment map, saturation, neighbour coupling): the bits reference can
  share the mistake; the f64 anchor (§3) can't. Neighbour coupling: tested by each token alone in every n position.
- R4: settled by ruling 1 (≥ 5000 teacher-forced positions per arm). R5: settled by ruling 6 (172 tok/s).
- R6: `axon-run --models` stages `.gguf` files only. The safetensors directories go into the kit with an explicit
  rsync (rehearsed on bella).
- R7: RAM. The fallback converts inside the ring workers, so there's no 8.1 GB anonymous Q8_0 arena for the 7B.
- R8: HF in BF16 rounds the dequantized weights (12 → 8 significant bits), so HF F32 is the faithful reference.
  I gate on BF16 as the scope says, and report F32 beside it.

## 9. Rollback
Everything sits behind `qt == F8_E4M3` or an FP8-only module. Reverting the PR brings back today's refusal
(`safetensors.rs:519`). No GGUF kernel, buffer or fingerprint changes except fast's counter (one constant).

## 10. As built (CP1, 55eeb14)
- Quantizer: in the F8 module `quant_warp` stores its f32 values at `act_f8_off(n)` of each act row (no call site
  changed); `quant_f8_tok` runs before each FP8 product (q/k/v and gate/up re-quantize the same rows: cheap, fusable).
  `qa [nb][K]` and `das [nb]` live in the cache's `BatchBufs::f8` (contiguous, token-major: the A3 layout).
- `gemm_f8`: 64×64 tiles, K stages of 128 bytes (not 256), two cp.async stages, rows padded to 144 B; whole-K mma
  chain. It met the f64 anchor on sm_120 at every §3 shape, so `AXON_F8_PROMOTE` was not built.
- FP8-native nets run no decode-step kernels: a single token is a one-row batched pass (no decode graphs; CP2 times
  tg). Pipelines, CPU/GPU splits, MoE and MLA refuse the F8 module (exact mode runs them as Q8_0).
- Conversions (head, embedding; exact mode's matrices) run on the host per matrix, 16 threads, written after the raw
  upload: no Q8_0 arena in host RAM. CPU `F8S` = 128 e4m3 bytes + the row's f32 scale per block, in the r8 arena.


## 11. CP1 results (0.5B, bella) and the rulings on them (lead, 2026-10-29)
**A.** fp8-ref vs HF F32: KL 4.5e-5, top-1 99.93 % → validated (≤ 1e-4): it stands in for HF on the 7B
(`hf_logits.py vs`, which on the 0.5B reproduces the HF-F32 scores to ±0.1e-3 KL / ±0.1 point). fp8-native (fast) vs HF
F32: decode KL 8.6e-3, top-1 94.4 %; batched 7.9e-3 / 94.9 %. vs BF16 (decode) 1.13e-2 / 93.6 %. Its CPU emulation
(e4m3-tok) vs F32: 7.9e-3 / 94.6 % (BF16 1.06e-2 / 93.5 %): the GPU is its emulation, so the loss is the W8A8
format's, not the kernels'. Per-128 activations: 5.2e-3 / 95.5 %: also below 97 %, so D2 stays per-token (the
pre-registered rule). fp8-q8 (exact): 2.5e-3 / 96.7 %. Q4_K_M: 6.0e-2 / 85.8 %. Stop line (KL > 0.02) not hit.
**Verdict (ruling 1): KL PASS, top-1 FAIL, by the W8A8 format, not the kernels; the bar is not moved.** The binding call
is the 7B's, same bars, vs fp8-ref. If the 7B fails top-1 ≥ 97 % while matching its emulation: stop and report.
**B, changed after its first run (ruling 3; disclosed).** First run (55eeb14's tree, arms of 294/204/68/160 positions):
decode top-1 274/294 vs the floor's 276/294 failed `assert_graded`'s "≤ 2 points behind and ≥ 94 %"; every other
bound passed in every arm (KL mean 1.28e-2 vs floor 1.65e-2 decode; launches in all four arms). Now: every arm
≥ 1000 positions (`Sizes::FP8`: 1014 / 1029 / 1029 / 1000) and top-1 ≥ floor − 2 binomial SE (√(n p (1−p)), p the
floor's rate) and ≥ 90 % (`Top1::Binomial`). KL mean ≤ 2× floor and the per-position bounds are unchanged (note: "at
most one position with KL > 0.5" doesn't scale with n). Every other gate keeps `Top1::Points(94)` and `Sizes::BASE`.
**B, max |Δlogit| (FP8 gate only, b354543; disclosed).** Under load 8.515 (floor 3.465). `gpu_fp8_load_diag`
(1029-205633-ac74, the arm's 1000 rows): the pool equals itself reversed and halved bit for bit, so no row or slot
mixing; each sequence alone reaches 8.212; the rows ≥ 6 are one sequence's tail logits (rank 151829 / 151924 of
151936, p_ref 5.7e-12 / 1.4e-13). Now: < 6 over the reference's top-20 (pool 4.087, floor 2.100), all logits < 12.
This bound (and the outlier count above) is the FP8 gate's only: no future fast kernel inherits it; its gate starts at
the strict bounds (< 6 over every logit, one KL > 0.5) and relaxes only on its own disclosed diagnosis.

## 12. CP2 results (7B, bella) and the ruling on them (lead, 2026-10-30)
**Accuracy** (RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic vs fp8-ref, 32 windows, 5823 positions; jobs 1029-201935-949b,
-bd1a, bbd9821): fp8-native fast decode KL 4.56e-3, top-1 95.86 % ±0.37; batched 4.49e-3 / 95.99 %. Its e4m3-tok CPU
emulation (16 windows): 4.40e-3 / 96.09 %, the GPU on the same windows 4.84e-3 / 95.34 %. fp8-q8 (exact) 1.21e-3 /
98.06 %. Q4_K_M 2.39e-2 / 92.00 %. **KL PASS, top-1 FAIL** (the format's, as on the 0.5B). HF BF16 7B: a pod item.
**Speed** (`bench7b.sh`, `--timing bella`, bbd9821's binary (the FP8 kernels unchanged since), 3 interleaved rounds;
median of the 3 rows, tok/s). **Both runs TAINTED** (desktop Xorg / zen-bin on the GPU):

| run | taint (mean / max) | arm | fp8 fast | fp8-q8 exact | Q4_K_M | fast / Q4 |
|---|---|---|---|---|---|---|
| 1029-201935-2a32 | 10.9 % / 71 % | tg128 | 32.03 | 53.26 | 85.21 | 0.38× |
| | | pp512 | 4090 | 3169 | 4225 | 0.97× |
| | | pp2048 | 4296 | 3675 | 4751 | 0.90× |
| 1030-081143-1f70 | 11.9 % / 44 % | tg128 | 31.85 | 50.20 | 101.05 | 0.32× |
| | | pp512 | 4240 | 3095 | 4812 | 0.88× |
| | | pp2048 | 4197 | 3560 | 5107 | 0.82× |

The fast tg128 rows sit at 31.5–32.4 in all 6 rounds (clean round 31.46): a 3× gap to Q4_K_M is far outside the taint.
The §6 decode bar computed for bella, 0.9 × Q4 tg × 4.68/7.68, is 46.7 (run 1) / 55.4 (run 2): **fast fails it**.
**Ruling (lead, 10-30):** fast FP8 on bella fails both pre-registered bars (decode 32 vs 47–55; 7B top-1 95.9 vs
97 %). #177 ships as the loader plus exact mode: exact is the default, so an FP8 checkpoint runs as Q8_0:
The 7B passes both accuracy bars against the CPU FP8 reference (KL 1.2e-3, top-1 98.1 %), while the 0.5B scores 96.7 % top-1 against HF F32, below the 97 % bar. Fast FP8 stays behind `--numerics fast`, documented as failing its bars on sm_120 and unmeasured on H100.
**Known cause of the decode miss:** an FP8-native net runs a single token as a one-row batched pass (`gemv_f8` plus
the batched path's per-layer launches) with no decode-step kernels and no CUDA graphs (§10). Follow-up, not in this
PR: give F8 nets the decode-graph GEMV path, then re-gate on bella and the H100 (roadmap).

## 13. sm_89 (#190, 2026-11-04)
The §3 anchor first ran on sm_89 at main af281d9 (a 4090 pod) and failed: `gemm_ref_f8` missed it, and so did
`gemm_f8`, since the two agree bit for bit. The cause is the instruction, not our code. On sm_89,
`mma.sync … e4m3.e4m3.f32` keeps only about 14 bits of each k32 step's sum: it cuts its terms, the incoming
accumulator among them, about 13 bits below the largest. That rule gives #190's output exactly (−155408 against
an exact −155394.285), though it does not fit every output of the diagnostic. This is the narrow in-mma
accumulator §3 was written to catch. Before 2026-11-04 the §3 checks ran only on bella (sm_120); the H100 never
ran them.
- Measured on the 4090 (`gpu_fp8_mma_diag`, 1104-195209-4f1e): worst error at the §3 shapes relative to the
  tolerance, at K 128 / 896 / 4864:

  | path | 4090 | bella (1104-194742-ccb2) |
  |---|---|---|
  | e4m3 chain (as of main) | 173× / 114× / 36× | 0.062× / 0.078× / 0.050× |
  | accumulator moved into f32 every 4 mmas (128 K: the planned `AXON_F8_PROMOTE`) | 173× / 32× / 4.0× | 0.062× / 0.018× / 0.005× |
  | accumulator moved into f32 after every mma | 67.6× / 13× / 1.7× | 0.039× / 0.023× / 0.006× |
  | the codes as f16 (exact: e4m3 ⊂ f16), two `m16n8k16` f16 → f32 mmas per k32 step | 0.124× / 0.176× / 0.131× | 0.089× / 0.120× / 0.095× |

  No promotion schedule can fix a cut that happens inside the instruction.
- Built: `mma_f8` in `fp8.cu`. `__CUDA_ARCH__ >= 1200` keeps the e4m3 mma (the sm_12x cubin is unchanged: its code
  is the same and md5s are identical). The `#if` keys on the compile target, not the card: an sm_120 card whose
  NVRTC lacks sm_120 gets older PTX and the f16 path, correct and slower (`code_target` is in the identity). Older architectures convert each fragment register to f16 (`cvt.rn.f16x2.e4m3x2`)
  and run the two f16 mmas on the same fragments, so `gemm_f8`, `gemm_ref_f8` and their loads and tiling don't
  change. `-DAXON_F8_E4M3_ACC` forces the e4m3 mma, so its speed can still be measured.
- Cost on the 4090 (`gpu_fp8_gemm_speed`, `gemm_f8` alone, nb 512, medians of 9 × 20 launches): 1.30–1.55× the
  e4m3 time. At the 0.5B and 7B shapes that is 98–185 TFLOPS with e4m3 against 72–138 with f16 (1104-195657-375e).
- Every target below sm_120 takes the f16 path: sm_90 (Hopper; its e4m3 accumulation is reported at about 14 bits
  too, CLAIMED: DeepSeek-V3's report, wgmma on H800) and sm_100 among them. Neither has run the §3 anchor; the
  NVRTC-only test `nvrtc_fp8_product_step_by_target` pins the routing (the e4m3 mma in the PTX at compute_120 only).
  A1's H100 log (1029-160204-d540, MEASURED) has sm_90a's e4m3 wgmma at 1.4e-3 to 3.6e-3 rel-rms and its f16
  wgmma flat at ~3e-4. The e4m3 values match this section's 13-bit rule within 6 % at seven points (ESTIMATED: a
  model compared against the log, not an anchor run; [log](../log/2026-10-29-a1-fast-probe.md)). **That per-128
  promotion makes e4m3 wgmma Hopper's fast path is unsupported:** A1 never promoted inside a range, and d540 has no
  chain shorter than 256 K, so it can't locate the cut; on sm_89 the cut is inside the instruction (the table above).
  The same model predicts per-128 still misses the anchor (about 3.5× at K 3584, 18× at K 896).
  WP-A3's first step is `check_anchor` on both forms on an H100; until then its route is the f16 one (§3's pointer),
  whose measured ceiling is 454 TMAC/s (`a1_peak_f16_rs_n64`: one form, RS n64 at 2 WG/SM).
- `NUMERICS_VERSION_FAST` 2 → 3: fast-mode bits change below sm_120 (identity.rs's rule;
  [lead ruling](https://github.com/HaseebKhalid1507/Axon/pull/191#issuecomment-6651890843):
  no waiver).
