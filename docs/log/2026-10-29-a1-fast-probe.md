# WP-A1: the H100 probe of the `--numerics fast` GEMM candidates: VALID, Track A OPEN, then shelved (2026-10-29)

- Run 2026-10-29 (job `1029-160204-d540`); recorded 2026-11-28 from PR #176's two closing reviews. Branch
  `feat/a1-fast-probe` (draft PR #176, never merged), head `1360c3b`, base main `333276d`; tag
  `archive/wp-a1-probe-1360c3b`. Rules: issue #174 and its Amendments
  [1](https://github.com/HaseebKhalid1507/Axon/issues/174#issuecomment-6504909105) and
  [2](https://github.com/HaseebKhalid1507/Axon/issues/174#issuecomment-6505601176), all filed before any H100 data.
- **Status: shelved** with FP8 fast mode and the datacenter tier ([roadmap](../roadmap.md#shelved-for-now), 11-12),
  not by its own rule. The code stays on the branch: it is test-only, and nothing on main runs it.
- Reviews: shady [8/10 CLOSE-AFTER-RECORD](https://github.com/HaseebKhalid1507/Axon/pull/176#issuecomment-7245666027),
  Fable [7/10 DO-NOT-SHIP / close](https://github.com/HaseebKhalid1507/Axon/pull/176#issuecomment-7245753662).
  This entry is the record they asked for.
- Labels: **MEASURED** (job cited), **CODE** (file:line at `1360c3b`), **ESTIMATED** (a model, not a run).

## Goal

Track A's first step in the beat-vLLM plan: one H100 hour (budget $4) to decide, by rules fixed before booking,
whether a `--numerics fast` GEMM on Hopper could carry the datacenter target. Two candidates on T3's skeleton
(#150, [log](2026-10-26-w4a8-probe.md)):
- **(a) FP8 W8A8:** SS `wgmma … e4m3.e4m3`, f32 accumulator, one epilogue `acc · ws[row] · xs[token]`.
- **(b) W4A16:** Q4_K nibbles to f16 in registers, RS `wgmma … f16.f16`.

The rules (#174), each on the median of the family's best counting tile:
1. FP8 gate 3584×18944 (K × rows) nb 1024 **< 350** TMAC/s → Track A closed.
2. W4A16, same cell, **< 230** → drop W4A16 (not Marlin-parity).
3. down 18944×3584 nb 128 with split-K or stream-K **< 180** for both → classic M1 out.

## Method (CODE; the full write-up is the [branch's log][blog])

- **`src/cuda/probe_fast.cu`, test-only:** never in KERNELS. tests.rs builds it as a module of its own from hopper.cu's
  helper prefix. It uses a persistent grid of #SMs with 384 threads per CTA:
  - one TMA producer thread (setmaxnreg 40);
  - two consumer warpgroups (setmaxnreg 232) that accumulate in f32 over the CTA's K range.
  - Every mbarrier wait traps after 4 s.
- **Five kernels:**
  - `probe_fp8_128x64` and `probe_fp8_128x128`: SS `m64n64k32` e4m3;
  - `probe_fp8n128_128x128`: SS `m64n128k32`, Amendment 1's wide-N tile;
  - `probe_w4a16_128x64` and `probe_w4a16_256x64`: RS `m64n64k16` f16. LOP3 magic + HSUB2/HFMA2 give the exact nibbles,
    then one HFMA2 makes n·s − z.
  - Ceilings: `a1_peak_fp8_ss_n64`, `a1_peak_fp8_ss_n128` and `a1_peak_f16_rs_n64`.
- **Schedules:** tiles, split-K S or stream-K, through one scheduler. Partials go through `atomicAdd` after
  `a1_zero_f32`, and the zeroing launch is inside the timed region.
- **Bench** (`cuda_a1_bench`):
  - cells: gate and down at nb 128 / 512 / 1024; q/wo and kv at nb 128 / 1024;
  - 9 interleaved rounds (one warm launch, then 3 timed launches per round), medians;
  - `gemm2s_q4_k` and `gemmh2_q4_k` in the same rounds, on the same Q4_K weights;
  - operands are synthetic e4m3 codes (exponent field 3..12) and synthetic Q4_K;
  - each cell is checked against a CPU f64 reference: FP8 within 0.1 / 0.5 (rel-rms / rel-max), W4A16 within
    0.005 / 0.03. A tol FAIL cell doesn't count for the rules.
- **Session** (`scripts/a1/a1_h100.sh` → `cuda_a1_session`): the sm_90a compile check, memcheck on the tiny shapes
  first, the tiny and ragged shapes, the peaks, then the bench, with an nvidia-smi trace every 500 ms.
  `scripts/a1/a1_verdict.py` applies the rules and validity checks V1–V5 to the log mechanically; `a1_battery.py`
  proves them on 27 synthetic logs.
- **Rehearsal:** on bella, job `1029-155744-7494` (sm_120, so VOID by design).

## Result (MEASURED, job `1029-160204-d540`)

- **Setup:** H100 80GB HBM3 SXM (RunPod), 700 W limit, 132 SMs, driver 595.91.07, NVRTC 13.2, kit
  `a1-kit-1360c3b.tar`. The session test took 48.25 s (job wall time 49.5 s); the pod cost $0.53 (7 min).
- **Log:** [gate-logs `60fa096`][log].
- **VALID.**
  - Tolerance: 185 checks PASS (85 bench cells, 100 ragged), 0 FAIL. `grep -c 'tol PASS'` gives 188 because the
    RULE 1, RULE 2 and WIDE-N lines repeat the words; the one `tol FAIL` hit is the table legend. shady's review
    counts the same 188 lines.
  - memcheck: 0 errors on all 6 sanitized stages, and every tiny and ragged stage reads `ok`.
  - All five kernels: 168 registers, 0 spill, 0 stack.
  - V3 scaling: 13.99 / 8.03 / 7.97 / 14.55 / 8.04, against bars of 9 / 4.5 / 4.5 / 9 / 4.5.
  - Rule-cell spreads: 2.13 / 1.06 % (FP8 / W4A16 gate nb 1024), 0.74 / 0.93 % (FP8 split-K / W4A16 stream-K down
    nb 128).
  - gemmh2 at gate nb 1024: 115.68 TMAC/s, −0.7 % vs T3's 116.5.
  - V5: nothing was compiled in the job.
- **Ceilings** (raw, 2 WG/SM): SS e4m3 n64 902.6, **SS e4m3 n128 914.2**, **RS f16 n64 454.1** TMAC/s.
  - FP8 SS: **482** TMAC/s is 53 % of its 914 ceiling.
  - W4A16 RS: **249** is 55 % of its 454.

```text
A1 WIDE-N fp8n128_128x128: CLEAN (gate nb 1024 counts, spread < 5 %, scaling ok, every cell tol PASS, tiny and ragged ok): a rule-1 KILL may close Track A
A1 VALIDITY: VALID
A1 RULE 1 FP8 gate 3584x18944 nb 1024 (best readable tile: fp8n128_128x128): median 482.17 TMAC/s (raw 482.1681, tol PASS) vs 350: PASS (FP8 can carry M1'; WP-A2 next)
A1 RULE 2 W4A16 gate 3584x18944 nb 1024 (best readable tile: w4a16_256x64): median 248.61 TMAC/s (raw 248.6059, tol PASS) vs 230: PASS (Marlin-parity class: keep (b))
A1 RULE 3 down 18944x3584 nb 128 with split-K: fp8 240.55 (fp8_128x64_splitk2), w4a16 182.97 (w4a16_256x64_streamk) vs 180: PASS (at least one candidate >= 180)
A1 VERDICT: Track A OPEN (FP8 passed: WP-A2 next); W4A16 KEEP; classic M1 IN
```

Median TMAC/s of real MACs; (x) = / gemmh2 of the same run; ~ = host-launch-sensitive (no rule reads one).

| shape (K × rows) | nb | gemm2s | gemmh2 | fp8_128x64 | fp8_128x128 | fp8n128_128x128 | w4a16_128x64 | w4a16_256x64 |
|---|---|---|---|---|---|---|---|---|
| gate 3584×18944 | 128 | 80.27 | 78.34 | 218.25 (2.79x) | 185.68 (2.37x) | 190.76 (2.44x) | 154.25 (1.97x) | 130.03 (1.66x) |
| gate 3584×18944 | 512 | 91.93 | 112.00 | 391.61 (3.50x) | 401.55 (3.59x) | 422.37 (3.77x) | 219.61 (1.96x) | 218.06 (1.95x) |
| gate 3584×18944 | 1024 | 92.52 | 115.68 | 400.73 (3.46x) | 460.73 (3.98x) | **482.17 (4.17x)** | 224.38 (1.94x) | **248.61 (2.15x)** |
| down 18944×3584 | 128 | 80.14 | 49.63 | 195.76 (3.94x) | 111.41 (2.24x) | 115.35 (2.32x) | 97.52 (1.96x) | 55.56 (1.12x) |
| down 18944×3584 | 512 | 82.69 | 102.27 | 432.63 (4.23x) | 475.76 (4.65x) | 501.46 (4.90x) | 197.18 (1.93x) | 217.70 (2.13x) |
| down 18944×3584 | 1024 | 94.54 | 104.56 | 443.28 (4.24x) | 490.74 (4.69x) | 513.55 (4.91x) | 198.64 (1.90x) | 220.20 (2.11x) |
| q/wo 3584×3584 | 128 | 67.90 | 44.61 | 132.88 (2.98x) | 87.38 (1.96x) | 91.05 (2.04x) | 77.26 (1.73x) | 47.20 (1.06x) |
| q/wo 3584×3584 | 1024 | 88.38 | 95.55 | 326.57 (3.42x) | 374.81 (3.92x) | 390.23 (4.08x) | 179.16 (1.88x) | 197.62 (2.07x) |
| kv 3584×512 | 128 | 9.06 ~ | 6.68 ~ | 20.15 (3.02x) ~ | 13.89 (2.08x) ~ | 14.54 (2.18x) ~ | 11.33 (1.70x) ~ | 6.92 (1.04x) ~ |
| kv 3584×512 | 1024 | 78.47 | 47.77 | 152.92 (3.20x) | 102.90 (2.15x) | 107.42 (2.25x) | 85.89 (1.80x) | 53.69 (1.12x) |

## Caveats: what the verdict does not say

### 1. The SM clock was never recorded, so 482 is a burst upper bound (shady)

- **The trace missed the clock columns.** The `A1 CLOCKS` line has power (122 / 141 / 185 W min / median / max),
  temperature (28–29 °C) and event reasons (`0x…0` / `0x…4`), but no `clocks.sm` and no `clocks.mem`.
- **The parser expected the query's alias names.**
  - The job queries `clocks.sm,clocks.mem` ([`a1_h100.sh:66`][sh]).
  - nvidia-smi writes the canonical names in the CSV header: `clocks.current.sm [MHz]`, `clocks.current.memory [MHz]`.
    That is MEASURED on avante's nvidia-smi 620.70 on 11-28, and the H100 log's own device line shows the same
    renaming (`clocks.max.mem` → `clocks.max.memory [MHz]`).
  - `smi_trace` keys each column by the header's first word and looks up `clocks.sm`. A missing key is skipped
    without a word ([`a1_verdict.py:239`, `:256–258`][vpy]).
  - The battery's fake trace used the header the parser expects, so it never caught this.
- **So the numbers are a burst:**
  - about 7 s of bench (14 samples) in a 48-s session;
  - a cool die (28–29 °C), never above 185 W sampled;
  - L2-warm weights.
  - SW power cap (0x4) was set in at least one sample, which at ≤ 185 W suggests the 500-ms samples don't resolve
    the bursts (with no clock column, the trace can't show what that sample coincided with).
- **482 TMAC/s is an upper bound for a sustained serving GEMM, not a forecast.** The verdict stands: clocks were not
  a rule input, and no margin hinges on them (482 vs 350, 249 vs 230, 241 vs 180).

### 2. The FP8 number is e4m3 tensor-core accumulation, which main excludes below sm_120 (Fable)

**The error is about 1000× f32's.** The products are exact, so f32 accumulation would land near 1e-6. The log has
instead (MEASURED, its `A1 TOL` lines):
- FP8, whole-K cells: **1.4e-3 to 3.6e-3 rel-rms**, up to 3.4e-2 rel-max;
- W4A16: 2.83e-4 to 3.05e-4 in every cell, flat in K and in range length. That is fp16 rounding of the weights
  (≈ 2⁻¹¹/√3), with no accumulation term.

`A1_TOL_FP8` (0.1 / 0.5) was pre-registered loose for this reason (#174: "keeps ~14 bits, so this is a loose
structural check"), 28–70× above what was measured. So a tol PASS says nothing about accumulation, no rule read the
errors, and [the result comment][rc] quotes none. (Fable's #176 review said "nobody looked at the values"; his
[#282 review][f282] withdrew it.)

**The FP8 error matches the sm_89 law** ([fp8-weights.md §13][s13]): each e4m3 step cuts its terms, the incoming
accumulator among them, about 13 bits below the largest. Fable's numpy model applies that rule to the probe's
operand distribution, with the accumulator restarted at each split-K or stream-K range. No parameter is fitted:

| K | K in one chain | d540 cells | measured rel-rms | 13-bit model (ESTIMATED) |
|---|---|---|---|---|
| 3584 | 3584 | gate, q/wo, kv, tiles | 1.43e-3 to 1.57e-3 | 1.51e-3 |
| 3584 | 1792 | q/wo nb 128 `fp8_128x64_splitk2` | 1.06e-3 | 1.06e-3 |
| 3584 | 768 / 1024 | q/wo nb 128 `fp8_128x128_splitk4` | 7.48e-4 | 7.55e-4 (896) |
| 3584 | 256 | kv nb 128 `*_splitk14`, `*_streamk` | 3.71e-4 | 3.89e-4 |
| 18944 | 18944 | down, tiles | 3.49e-3 to 3.57e-3 | 3.45e-3 |
| 18944 | 9472 | down nb 128 `fp8_128x64_splitk2` | 2.45e-3 | 2.49e-3 |
| 18944 | 4608 / 4864 | down nb 128 `fp8_128x128_splitk4` | 1.78e-3 | 1.76e-3 (4864) |

All seven points agree within 6 %.

**What follows:**
- **Rule 1's 482 is on an instruction main doesn't run.** Since #190, every target below sm_120 takes the f16 path,
  because e4m3 `mma.sync` missed the §3 anchor on a 4090 by up to 173×. The probe's `wgmma … e4m3.e4m3`
  ([`probe_fast.cu:134–155`][e4m3]) is the Hopper form of the same thing.
  - In the model, whole-K chaining at the gate shape is about 30× outside §3's tolerance.
- **§13's "per-128 promotion is the fast path" on Hopper is unsupported.** The probe never promoted inside a range,
  so the log can't settle it; its shortest chains (256 K) still show 3.7e-4.
  - The same model predicts a miss anyway: per-128 leaves about 3.5× (K 3584) and 18× (K 896) over the anchor;
    promoting after every instruction leaves 1.8× and 10×.
  - Main's 4090 table has the same shape (32× and 13× at K 896).
- **On the f16 route the ceiling is 454 TMAC/s, not 914** (`a1_peak_f16_rs_n64`).
  - Rule 1's 350 is 77 % of 454.
  - The nearest measured point for an FP8 kernel on that route is **W4A16 RS's 249, under rule 1's 350**. It is the
    same RS f16 instruction, at 55 % of its ceiling.
  - The RS form also needs one operand in smem as f16, so the activations need an f16 copy. Main's D2 layout keeps
    `qa` as e4m3 bytes, which was fixed for the SS form. The copy is exact (e4m3 ⊂ f16); its cost is bytes, 2 per
    activation where the SS form moves 1, not numerics.
- **So "Track A OPEN (FP8 passed)" is true of the pre-registered rule and not shown at main's numerics.** The rule
  was applied honestly on 10-29: main's anchor was written after the run, and #190 landed on 11-04.

**Limits of this finding:**
- It is a model compared against the log at seven points, not an anchor run.
- d540 can't locate the cut: it has no chain shorter than 256 K. "Inside the instruction" is sm_89's measurement
  (§13's table). Fable's second check ([#282][f282]) leans the same way and is a model too: a variant that sums the
  32 products exactly and cuts only at the accumulator carry misses the seven points by 9–39 % at 11 bits and 30–45 %
  at 12, where the 13-bit rule is within 6 %. Every variant predicts a per-128 miss (2.5× to 29× over the anchor).
- The operands are the probe's (log-uniform over 9 octaves); real weights differ in size, though not in kind.
- The decisive test is `check_anchor` on an e4m3 wgmma kernel and an f16 one on an H100, and pods are paused.

### 3. Speed only (shady)

The operands are synthetic, so A1 says nothing about quality. WP-A2 measured that afterwards, on bella:
- per-token e4m3 lost top-1: 94.4–94.9 % on the 0.5B (CP1), 95.9 % on the 7B (CP2), against 97 %;
- 7B fast decode ran 32 tok/s against a 47–55 bar;
- #194 was closed ([fp8-weights.md §11–12](../design/fp8-weights.md#11-cp1-results-05b-bella-and-the-rulings-on-them-lead-2026-10-29)).

Read "482 TMAC/s, Track A OPEN" next to those, not as a green light.

### 4. What lifting the code would trip on (both reviews)

- **K must be a multiple of 256.** The host guards it (`a1_layout`), but the device computes `nblk = n / 256`
  ([`:200`][nb8], [`:360`][nb4]). Lifted as is, it would silently drop the last 128 of the 0.5B's K 896.
- **No bias / residual epilogue.** There is no `gm_store` bias, residual or swiglu
  ([`a1_put`, `:175–179`][put]).
- **Split-K and stream-K are atomic:** `atomicAdd` in arrival order, so fast mode only.
- **W4A16's f16 activations** were exercised on synthetic inputs only.
- **Registers.** `setmaxnreg` 40 / 232 balances only at 168 registers × 384 threads, and nothing asserts
  `regs == 168` (Fable). The consumers may also be budgeted at 168 rather than 232, which would leave
  `w4a16_256x64`'s 2-slot pipeline register-starved and bears on how much of 454 an RS kernel reaches.
- **Drift on main** (both fail safe): `CacheStatus::Pack` (#227) would VOID a run through V5, and
  `probe_fast_module`'s NVRTC line is wrong whenever a pack is present.
- **The kit is dead:** it is pinned to `axon-test-1360c3b`, and main's KERNELS have changed since. A rerun needs a new
  kit, a new rehearsal and an H100.

**WP-A3, if it comes, builds on the RS f16 kernel (`probe_w4a16_t`, [`:338–480`][rs]) with `cvt.rn.f16x2.e4m3x2` in
place of `a1_dq4`, not on `probe_fp8n128_128x128`.** Its first step is `check_anchor` on both forms on an H100, and its
speed bar gets re-registered against the 454 ceiling. It would cherry-pick kernels into `fp8.cu` behind `F8Route::Wgmma`,
not merge this harness.

## Code (permalinks at `1360c3b`)

`refs/pull/176/head` and the tag `archive/wp-a1-probe-1360c3b` keep these alive after #176 is closed.
- [`src/cuda/probe_fast.cu`][cu]: e4m3 wgmma [`:134–155`][e4m3], RS f16 wgmma [`:157–167`][rsw], the FP8 template
  [`:181–285`][fp8t], the RS W4A16 template [`:338–480`][rs], the peaks [`:509–593`][pk].
- [`src/cuda/qwen2/tests.rs`, the `a1_*` block `:10103–12237`][rs-tests]: `A1_TOL_FP8` [`:10242–10250`][tol].
- [`scripts/a1/`][a1]: `a1_h100.sh`, `a1_verdict.py`, `a1_battery.py`.
- [The branch's log][blog]: the full method, both pre-booking reviews and what they changed. Its status line ("No
  H100 has run it") predates the run.

## Why closed, not merged (both reviews)

- The probe returned its verdict, and its own body says it isn't meant to merge.
- It would add 2,136 lines of `#[ignore]`d, H100-only harness to tests.rs, reaching into `crate::cuda` internals and
  slicing KERNELS by comment text.
- The direction is shelved, and no gate host can run it (bella is sm_120; pods are paused).
- A draft whose body says "NOT RUN" is worse than a closed PR with this record.

## This PR's verification

Docs only (this entry, a roadmap row, two edits to fp8-weights.md): no code, no bench, no GPU. Every number above was
read from the d540 log at [`60fa096`][log] or from the two reviews; the rel-rms ranges were re-extracted from the log's
`A1 TOL` lines.

[blog]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/docs/log/2026-10-29-a1-fast-probe.md
[log]: https://github.com/HaseebKhalid1507/Axon/blob/60fa096b8085e6f89a7cd60e295839fffa7b29c0/2026-10/a1probe-1360c3b-h100/1029-160204-d540.log
[s13]: ../design/fp8-weights.md#13-sm_89-190-2026-11-04
[rc]: https://github.com/HaseebKhalid1507/Axon/issues/174#issuecomment-6507198666
[f282]: https://github.com/HaseebKhalid1507/Axon/pull/282#issuecomment-7246031549
[sh]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/scripts/a1/a1_h100.sh#L66-L68
[vpy]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/scripts/a1/a1_verdict.py#L228-L273
[a1]: https://github.com/HaseebKhalid1507/Axon/tree/1360c3b7c9bafdc9c180471702ba4def51f7273d/scripts/a1
[cu]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu
[e4m3]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L134-L155
[rsw]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L157-L167
[put]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L175-L179
[fp8t]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L181-L285
[nb8]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L200
[rs]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L338-L480
[nb4]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L360
[pk]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/probe_fast.cu#L509-L593
[rs-tests]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/qwen2/tests.rs#L10103-L12237
[tol]: https://github.com/HaseebKhalid1507/Axon/blob/1360c3b7c9bafdc9c180471702ba4def51f7273d/src/cuda/qwen2/tests.rs#L10242-L10250
