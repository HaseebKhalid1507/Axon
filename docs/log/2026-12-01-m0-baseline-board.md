# M0: the baseline board for multi-session serving and bigger models (pre-registration)

- 2026-12-01, main **`c3bc90d`**. Gojo (sa_gojo-m0) for the foreman. Plan: `specs/multiuser-bigmodels-plan.md`
  §4 M0 and §5.3 (workspace spec, Fable 5.2, 12-01).
- **Status: PRE-REGISTERED. Nothing has run.** This file is committed and pushed before the first M0 job (smoke
  or real) is submitted. Results are added later, under "Results", in new commits. The rules below are never edited
  after a job ran. A change after that point is an **amendment**: dated, with its reason and the job it follows, as
  release 0.1's board did (#270).
- No engine code changes. M0 adds scripts only: `scripts/m0/`, plus `scripts/agent_replay.py` (engine arms,
  vLLM / SGLang, dependency scheduling).

## Why

The plan orders five milestones on a guess: M1 (MoE sessions survive a switch), M2 (the RAM tier by default),
M3a (MoE in the pool), M12–M14 (many users). Each guess rests on a number that is 5–6 weeks old or was never
measured. Examples: Axon against vLLM / SGLang on agent traffic, the 30B on bella, and what llama-server's slots do
with gpt-oss. M0 measures those numbers on main, under rules fixed before the run. Each rule says which milestone
moves.

## What runs, and on what

| | |
|---|---|
| Axon | main `c3bc90d`. Its `src/`, `Cargo.*` and `.cargo/` are identical to `ec49545` (`git diff ec49545 c3bc90d -- src Cargo.toml Cargo.lock .cargo` is empty: only docs and scripts merged since). The binary is the post-merge build of `ec49545` (axon-postmerge, rel/dbg/md5 ALL PASS 12-01 01:05), `axon-ec49545`, sha256 `20c10fb46379d131feacd748c321775b66fce6e4f625b207751780e6f274a4fb`. The same bytes run on bella and on the pod |
| llama.cpp | upstream **b12387**, the official `ubuntu-cuda-13.5-x64` build (release 0.1's board; sha256-pinned in `scripts/release/boards/pod.sh`). Configuration: the 11-17 sweep's winner **A3**: `-np POOL//32768 -c np·32768 -kvu --cache-reuse 256 --no-cache-idle-slots -ub 2048 -fa on -ngl 99`, KV type as the cell's. MoE: `--n-cpu-moe` ladder (below) |
| vLLM | **0.34.0** (PyPI 2026-11-16), its defaults plus `--generation-config vllm` (greedy without the checkpoint's penalties) and `--enable-prompt-tokens-details` (cached tokens in usage) |
| SGLang | **1.0.0** (PyPI 2026-12-01 09:44 UTC), its defaults plus `--sampling-defaults openai` and `--enable-cache-report`. 1.0.0 is a few hours old. If it fails the pod's setup gate (install, toolkit, JIT check, start), the fallback is **0.5.23** (PyPI 10-30), and the board says so. The install recipe is the H100 showdown kit's (`pod_setup.sh`: uv venvs, FlashInfer's prebuilt kernels, the CUDA toolkit as wheels for SGLang's JIT) |
| Weights | GGUF (sha256 = HF, `models.tsv` rows): Qwen2.5-7B-Instruct Q4_K_M, Qwen3-8B Q4_K_M, gpt-oss-20b MXFP4, Qwen3-30B-A3B-Instruct-2507 Q4_K_M; smokes: qwen2.5-0.5b Q4_K_M, Qwen3-30B-A3B-Instruct-Pruned-2B Q4_K_M. vLLM / SGLang: **Qwen/Qwen2.5-7B-Instruct-AWQ** rev `b25037543e9394b818fdfca67ab2a00ecc7dd641` (int4 g128, `awq_marlin`; the 10-18 and 10-19 boards' checkpoint); smoke: Qwen2.5-0.5B-Instruct-AWQ rev `db09cd27`. Different weights and kernels from Axon's Q4_K_M: not bits-equal, the same comparison as 10-18 |
| bella | RTX 5070 Ti Laptop 12 GB (sm_120), 24 threads, 30 GB RAM, Haseeb's desktop. **Timing cells only in the owner-asleep window** (axon-run `--timing bella`, case's gate). The driver submits no bella timing job before that gate is live |
| pod | one RunPod RTX 4090 24 GB, secure (~$0.89/h), booked by the driver only after the local stubs pass. Models staged at boot (`--models`). 90 GB of disk: the venvs, the AWQ checkpoint and a 18.6 GB GGUF. Never two pods |

## The cells

| id | host | cell | arms | rounds | reads | rule |
|---|---|---|---|---|---|---|
| **B1** | bella | agent-32k (the 10-27 board's cell: `agent_replay.py board`, trace `board-trace-v1.json`, scale 0.15, clip 32768, the 600-s window), 7B **q8**, speeds 1 and 4 | axon, axon-cram, llama | 3 | U1's "today" on main (the 10-27 numbers predate the tier and sharing) | corroborates R2 |
| B1x | bella | the same, speed 1, 7B **f16** and Qwen3-8B **q8** | same | 3 | the same, for the other two identities | none (tail priority) |
| **B2** | bella | **synaps-4x8**, 7B q8 (below) | axon, axon-cram, llama | 3 | U1 today: TTFT turn / new / resume, burst tok/s, interactive ITL, re-prefill, warm | **R2** |
| **B3a** | bella | **switch**, gpt-oss-20b (below) | axon (`AXON_GPU_EXPERTS=auto`, ctx 32768, one at a time), llama (`-np 4 -c 131072`, `--n-cpu-moe` ladder) | 3 | U2: the price of a session switch alone | **R1** |
| B3b | bella | synaps-4x8, gpt-oss-20b, capped (send cap 1,200 s, drain 300 s) | same | 2 | U2: the wait behind another reply, what llama-server's slots do; M3a's bar | none |
| **B4a** | bella | Qwen3-30B-A3B `gen`: tg128, pp512, pp2100 | Axon `--gpu-experts auto` at ctx 8192 and 32768; llama-bench b12387 `-ncmoe` ladder | 3 (interleaved, one job) | the largest model on bella, never run | **R5** |
| B4b | bella | the same at `--gpu-experts 0` / `-ncmoe 48` (every expert on the CPU) | Axon, llama-bench | 3 | the bandwidth floor. Needs ~21 GB of RAM: runs only if it can be placed (12-01: **it can't**; NOT RUN, Stubs 5) | none |
| **P1** | 4090 | classic and mix (the H100 kit's `sd_client.py`: salted prompts, closed loop, classic = 519-token prompt / 512 out / N = 2C; mix = `prompts-mix-v2.jsonl`), C = 1 / 8 / 16 / 32 | axon (`serve --parallel 32 --ctx 8192`), vllm-awq, sglang-awq (context 8192) | 2 | whether the 13–24 % gap of 10-18 still stands (scope's WP-C0) | **R3** |
| **P2** | 4090 | agent-32k, speeds 1 and 4 (7B) | axon (default), vllm-awq (prefix caching on), sglang-awq (radix cache), each with **its own** KV pool (reported) | 2 | the agent tier against datacenter engines: never measured | **R6** |
| **P3** | 4090 | Qwen3-30B-A3B, classic workload, C = 1 / 4 / 8 | axon (`AXON_GPU_EXPERTS=auto`, one at a time), llama-server `-np 8 -c 65536 -ngl 99 -fa on` | 2 | the MoE serving gap, and M3a's bar | **R4** |

Arms: `axon` = `axon serve MODEL --ctx 32768 --parallel 16 --kv K` (main's defaults; MoE: no `--parallel`,
which a MoE refuses). `axon-cram` = the same plus **`--cache-ram 6G`** (the plan's Q9 default: 6 GiB pinned).
`llama` = b12387 at A3, given **Axon's GPU KV pool** as its budget (`cells.py probe` measures Axon's pool at the
start of each job; release 0.1's rule). llama MoE: `--n-cpu-moe` from 4 upward (4, 6, 8, …, 24): the first value
that starts and answers wins, which puts gpt-oss's experts on the GPU as far as they fit (harness_accept's ladder).
vLLM / SGLang size their own pools (`gpu-memory-utilization` / `mem-fraction-static` defaults). Both are told the
cell's context (32768 for P2, 8192 for P1). Their pools are read from their start logs and reported. Giving them
Axon's pool would not fit: on a 4090 Axon's 7B pool (≈ 338k tokens, Q4_K_M) is larger than what the AWQ weights
leave room for.

### synaps-4x8 (B2, B3b): `scripts/m0/cells.py`

Four Synaps main sessions on one server. All of them are primed (unmeasured) to 16,006 tokens, and every prompt
starts with the same **6,006-token** prefix (Synaps' system prompt and tools: the fan-out cell's S, the measured
p50). Main session *i* starts at 15·*i* s and sends 13 requests. Each turn adds 1,110 tokens (p50 d) and gets a
350-token reply (p50 351), so a session grows to 30,436 tokens. The sequence is: turn, turn, **spawn → a burst of
8 subagents → join**, turn, **idle G1**, resume, turn, turn, spawn → burst → join, turn, **idle G2**, resume, turn.

- **Turn:** sent 5 s after the previous reply (tool time).
- **Burst:** 8 new subagents, sent within 100 ms of the spawn reply's end. Each prompt is the prefix plus 1,110
  tokens of its own, with a 600-token reply. Each subagent then makes 2 follow-ups (+400 tokens, 300-token reply,
  4 s apart).
- **Join:** 2 s after the last subagent reply.
- **Idle gaps, counted from the previous reply's end:** main0 30 s / 5 min, main1 2 min / 30 s, main2 5 min /
  2 min, main3 30 s / 2 min.
- **Eviction.** Axon has no TTL, so a gap tests eviction, not time. The 30-s and 2-min gaps see only the cell's own
  traffic. Each **5-min gap also gets an evictor**: one chain of unique 8,192-token prompts (no shared prefix,
  16-token reply, 3 s apart) that starts 10 s into the gap. It has ⌈1.25 · POOL / 8,192⌉ requests, POOL being the
  budget the cell is sized for (Axon's pool from the probe; B3b: 131,072 = llama's 4 × 32k, the larger of its two
  engines'). So ≥ 1.25 pools of new KV land while that session idles.

That is 304 requests: 52 main, 64 new subagents, 128 subagent turns, 2 × ⌈1.25 · POOL / 8,192⌉ evictors. The
nominal wall is ≈ 11 min. The schedule is in `scripts/examples/m0-synaps-4x8.json`.

Classes: `turn` (main turns, spawn included), `join`, `resume-30s` / `resume-2m` / `resume-5m`, `new`,
`subturn`, `other` (evictors).

### switch (B3a)

Four sessions are primed to 23,006 tokens (the same 6,006-token prefix). Then come 12 requests, round-robin
main0..main3 three times, with **one request in flight on the whole server**. Each is sent 2 s after the previous
reply, adds 1,110 tokens and gets a 128-token reply. Every request is a switch, and its TTFT is the switch's price
alone. On Axon's one gpt-oss cache that is a re-prefill of everything after the shared prefix (≈ 17–20k tokens);
on llama-server's 4 slots it is the 1,110 new tokens, if its slot kept the session. Schedule:
`scripts/examples/m0-switch.json`.

## Metrics

From `agent_replay.py`'s runner (`_run_cell`; the 10-27 client) and `class_summary`:

- **TTFT** (send → first streamed token), p50 / p99 per class. A request **unserved** under a cap, or cut before
  its first token, counts as **infinitely late**: a backlog shows as "> cap", never as a smaller p50 computed over
  the requests that did get served.
- **U1 turn** = `turn` ∪ `subturn` pooled. **resume** per gap bucket. **new** = a subagent's first request.
- **burst tok/s**: per burst, the output tokens of its 8 first requests / (first send … last end); the median over
  the round's 8 bursts.
- **interactive ITL p99**: inter-token gaps of the main sessions' replies that fall while any burst is live.
- **re-prefill share**: prompt tokens the engine computed beyond the ideal cache (the tokens not in any prefix
  sent before), over all prompt tokens. Axon / vLLM / SGLang: `usage.prompt_tokens_details.cached_tokens`.
  llama-server: `timings.prompt_n`.
- **md5**: per request (the reply text). Axon is exact, so the axon and axon-cram arms must give **identical
  per-request md5s**. A mismatch is a finding (a determinism bug) and is reported as such.
- **agg tok/s** (P1, P3): completion tokens / wall (`sd_client.py`).
- **gen** (B4): Axon `gen` prompt-eval and decode tok/s; llama-bench's. Medians.

## Rounds, taint, reruns

- **Taint (per run):** the run's own foreign-GPU sampler (nvidia-smi pmon every ~5 s, processes outside the job's
  tree) has mean > 5 % or max > 25 %. That is axon-run's rule, measured over the run itself. B4: axon-run's job
  flag.
- **A round counts** when every arm's run in it is present and untainted. A round whose faulty runs have taint as
  their **only** fault is **replaced** by a new job with the next round number (release 0.1's rule). A round with any
  other fault (errors, an engine that failed) is **lost**: it counts toward the jobs used, it is never rerun, and it
  is reported. At most **2 × wanted** jobs per cell. A rerun never depends on a run's numbers.
- **Verdicts** need ≥ 2 counted rounds (B1, B2, B3a: 2 of the 3 wanted; P1, P2, P3: 2 of 2). Rules read **medians
  over counted rounds**, and a ratio is a ratio of medians. With exactly 2 rounds, both must fall on the same side of
  a threshold. Otherwise the verdict is **SPLIT: no change to the plan**.
- Fewer counted rounds than needed: **NOT READ**, with the reason (taint, budget, RAM, window).
- **Owner input (pre-run clarification, 12-01, made before any job was submitted).** case's owner window
  (axon-run, 12-01) taints a `--timing bella` job during which Haseeb used bella: "OWNER_ACTIVE during run". A
  round whose job carries it is a **taint** round (replaced), the same as GPU taint. A lost round stays lost.

- **Harness-bug void (clarification during the run, 12-01 ≈ 08:45 EST, after P3 r0 / r1 failed and before any P3
  round on the fixed harness).** The Arms paragraph promises llama's `--n-cpu-moe` ladder for a MoE. pod.sh's P3, and
  P0's MoE smoke, never passed it. So llama-server b12387 started Qwen3-30B-A3B with `-ngl 99`, all 48 layers' experts
  on the 4090 (Q4_K_M ≈ 18.6 GB) beside 6 GiB of f16 KV (`-c 65536`), and died at context creation (`cudaMalloc 6144
  MiB … failed to allocate buffer for kv cache`; jobs 1201-074402-6cae and 1201-074935-2f54). The harness didn't run
  the registered configuration, so llama did not fail under it.
  - Those two rounds are **void**: neither counted nor lost, outside the 2 × wanted bound, replaced by **P3 r2 / r3**.
    `read.py`'s `VOID` names them, and the board lists them.
  - No rule reads any run of a void round. That includes Axon's, whose runs in them completed: P3's verdict reads r2 /
    r3 only. No P3 number was looked at for this decision. llama never started, and Axon's r0 / r1 runs were not opened.
  - The fix: `NCMOE=4,6,…,24` in pod.sh, the Arms paragraph's ladder verbatim (rung 0, every expert on the GPU, is
    what r0 / r1 ran). P3 and P0's MoE smoke pass it. `serve_c.py` stops a MoE llama arm without a ladder. Each llama
    run records the rung that came up, and R4 reports it.
  - A new harness needs its own P0 ("Stubs" 4), so P0 runs again (P0-r1). It adds llama-server's start on the 30B
    through the ladder at C = 1, so a ladder that can't place the 30B stops the lane before a P3 round.
  - A void is only for a harness that didn't run the registered configuration. An engine that fails under its
    registered configuration stays **lost**.

- **The bella smoke's rule (clarification during the run, 12-01 ≈ 10:50 EST, after smoke 9d8c and before any B
  cell).** Stubs 3's smoke is a normal job (no `--timing`), so it runs while Haseeb is awake. His desktop (Xorg,
  synaps-desktop, zen) keeps bella's GPU at 10–25 % SM, so the harness's own sampler taints the smoke's runs.
  queue.py required every smoke run to be "clean" and stopped the bella lane on 9d8c's taint-only runs (10:38). The
  smoke is a functional check, not a timing read. It **passes** when:
  - its job has rc 0 and prints `M0 JOB END ok`;
  - its log has no failure line: a failed arm, a STOP, a client's rc ≠ 0, or a gen30b.sh failure;
  - **every expected run** is present, with **no fault but taint**. The expected runs are `read.py`'s `SMOKE`:
    10 runs, plus gen's `res.tsv`.

  Taint is logged, not fatal. Any other fault stops the lane. No cell's configuration, rounds or rules change: a
  real cell's taint still makes its round a taint round.
- **Smoke 9d8c is not accepted (12-01, the same clarification).** Read against that rule, it fails for a reason
  other than taint: **Axon's two MoE arms never started**. Those are switch-moe and synaps-moe, on the Pruned-2B.
  - **Cause.** The smoke exported `AXON_KV_PAGES=512` (the dense cells' smoke pool) for every cell. Axon ec49545
    refuses a set page count where there is no paged pool, and a MoE serves one request at a time. So Axon said "a
    paged KV pool (kv_pages); not even 2 fit …" and exited 2.
  - **Why the check passed it.** A refused engine writes no run file. The smoke's check looked only at the files
    that existed: "CHECK 8 run file(s)", each taint or clean. Without the taint, the old rule would have passed a
    smoke that never started B3a / B3b's Axon arm.
  - **The real cells are not affected.** bella.sh STOPs a real cell when `AXON_KV_PAGES` is set, and B3a / B3b start
    Axon the way the MoE smoke cells do, minus that variable. The smoke had simply never tested them.
  - **The fix.** `AXON_KV_PAGES=512` applies to the dense 0.5B smoke cells only. `read.py check` lists every expected
    run that is missing (`CHECK MISSING`), for the smoke and for the bella cells. queue.py judges the smoke by the
    rule above, from the result files and the log's failure lines, not from the CHECK lines.
  - **The test.** `selftest.py smoke` runs bella.sh smoke end to end on fake engines. Its fake nvidia-smi taints
    every run, and its fake Axon refuses `AXON_KV_PAGES` on a MoE as ec49545 does. The fixed script passes; 9d8c's
    script fails on the missing Axon runs.
  - **What runs next.** A new harness needs its own smoke, one per harness as with P0: **smoke r1**, a normal job,
    before the night's window. The B cells run only on the harness whose smoke passed.

## Decision rules (written before any run)

- **R1 (B3a).** Axon's gpt-oss **switch TTFT p50** < **2.0 s** → **M1 drops behind M2**. At ≥ 2.0 s, M1 stays
  first. (The plan expects ≥ 30 s: 17–20k tokens at ~500 tok/s.) llama-server's switch p50 is reported next to it:
  M1's bar (≤ 0.5 s).
  *Note (12-01, during the run, before any B3a job):* okarin's #285 work and shady's review found that **R1 cannot
  fire on bella**. Every switch adds 1,110 new tokens, and at bella's ~509 tok/s of prefill that alone is ≈ 2.2 s,
  above R1's 2.0 s. On bella R1 can only hold (M1 stays first). Its reading is still reported. The plan's M1 bar is
  amended (plan §M1) to **switch − stay ≤ 0.5 s over ≥ 9 pairs on bella**. B3a sends switches only (no stay
  requests), so M0 does not read the amended bar: it is M1's own acceptance test. R1 itself is unchanged.
- **R2 (B2).** **axon-cram meets every U1 target B2 measures** → **M2 is only the flip, and M4 moves up** (on the
  tier / engine line, M4a and M4b come straight after M2's flip). The targets: U1 turn p50 ≤ 0.15 s and p99 ≤ 1 s;
  resume p50 ≤ 0.5 s in **each** gap bucket; new p50 ≤ 1.5 s; burst tok/s ≥ 390; interactive ITL p99 ≤ 150 ms;
  re-prefill share ≤ 2 %; per-request md5 equal to the axon arm's. Any target missed → R2 does not fire, and the
  missed targets are listed (they are M2's work).
  **Validity:** the cell must have evicted. On the axon arm, the median **computed** tokens of the `resume-5m`
  requests must be ≥ 50 % of their tokens beyond the shared prefix. If not, R2 is **NOT READ (no eviction)**.
  Reported beside it, not part of the rule: which targets the default `axon` arm meets today, and llama's numbers.
  B1's axon-cram resume p50 per bucket corroborates. If B1 contradicts B2 on the resume target (one ≤ 0.5 s, the
  other > 0.5 s), the board says so, and R2 follows B2 (U1 is defined on synaps-4x8).
- **R3 (P1).** Axon / vLLM-AWQ **aggregate tok/s, classic, C = 32** (the 10-18 cell): **≥ 0.95 → Track U starts with
  M12 and M13. < 0.80 → M14 first.** From 0.80 to 0.95: the plan's order (M12, M13, M14). Mix C = 32 and C = 8 / 16
  are reported. If mix falls on the other side of a threshold from classic, the board flags it, and R3 still follows
  classic (comparability with 10-18).
- **R4 (P3).** llama-server `-np 8` / Axon **aggregate tok/s at C = 8** (Qwen3-30B-A3B, 4090) **> 2.0 → M3a is
  also Track U's first item** (ahead of M12 / M14). Reported beside it: Axon's C = 8 / C = 1 (M3a's 4090 bar is
  ≥ 2.5× one stream).
- **R5 (B4a).** Axon **tg128**, Qwen3-30B-A3B on bella, `--gpu-experts auto --ctx 8192`, median of 3: **< 25 tok/s →
  U5's bella target becomes gpt-oss-20b, and M7 moves ahead of M8.** At ≥ 25, U5's bella target stays the 30B
  (≥ 40 tok/s). llama.cpp's best `-ncmoe` row is reported, and so is the 32k-context row.
- **R6 (P2; new, M0's own).** Q = Axon's **TTFT-turn p50 at speed 1** / the **best** of vLLM and SGLang (lower is
  better).
  - **Q > 1.25 in both rounds** → M12's premise ("it plays to Axon's better tier", plan §3.6) fails on a 4090:
    **Track U starts with M14**, whatever R3 says.
  - **Q ≤ 1.0 in both rounds, with Axon's goodput ≥ 0.9× the best's** → the premise holds, and R3 decides Track U's
    start.
  - Otherwise: no change. Speed 4, resume and re-prefill are reported.
- **Order of application:** Track S's first item is M1, then M2 per R1 / R2. Track U's first item is M14 if R6
  fails, else R3's choice. Then R4 can put M3a in front of it. Track B: R5.

## Budget and stop rules

- **Pod: ≤ $6 for M0** (the plan's $3; Haseeb's $20 for the whole track, from $79.23 since 10-26). ESTIMATED: P0
  0.4 h, P1 0.5 h, P3 0.2 h, P2 2 × 1.1 h, boot and the idle reap 0.4 h ≈ 3.7 h ≈ **$3.3**. One rerun round of P2:
  ≈ $4.3. The driver logs each pod's spend after every job, submits **no pod job once M0's pods have spent $5.50**,
  and reports the cells left as NOT READ (budget). If the P0 smoke fails, the pod lane stops and the pod goes down.
- **bella: ≈ 10 h** of `--timing bella` in owner-asleep windows (B4a 0.5, B3 2.8, B2 2.3, B1 4.0, B4b 0.3), plus
  B1x's 3.5 h at tail priority. Never kill an owner process. If bella is held, wait.
- **Order:**
  - pod: P0 → P1 → P3 → P2 r0 → P2 r1 (decision-bearing first). After 12-01's P3 void: P0-r1 (the fixed harness's
    smoke) → P3 r2 → P3 r3, on the same pod, after P2 r1.
  - bella: B4a → B3a r0 → B2 r0 → B3a r1 → B2 r1 → B3a r2 → B2 r2 → B3b r0–r1 → B1 r0–r2 → B4b → B1x r0–r2,
    then the taint replacements in the same cell order. Rounds interleave across cells, so no cell has all its
    rounds in one desktop / thermal state. (Pre-run clarification: B3a and B3b are separate jobs, so a job ends
    sooner and fits the owner window.) (12-01, during the run: B4b leaves the order, NOT RUN; see Stubs 5.)
  - One job per cell round (`scripts/m0/queue.py`; release 0.1's queue). A job with rc ≠ 0 (a STOP, its bound, an
    OOM) stops its lane: nothing is retried blind.
  - Pod booking: the driver books the pod itself, `axon-pods up 4090 --hours 5 --disk 90` with the four GGUFs at
    boot, right after submitting P0. The timing autoscaler's pod has 50 GB of disk, and M0 needs ≈ 54 GB.

## Stubs before anything is spent

1. `scripts/m0/selftest.py` (avante, no GPU, no model): every cell on fake engines in each engine's dialect
   (`fake_engine.py`), the readers on synthetic results, the driver on a fake axon-run.
2. jade: the same selftest from a staged copy of the commit, on another host's Python. (Pre-run clarification:
   over ssh, because axon-run runs scripts on bella only. CPU, fake engines, minutes.)
3. bella (one short **non-timing** job, small models): every bella cell script on qwen2.5-0.5B and the Pruned-2B
   MoE, with real Axon and llama-server. One per harness. (Clarification 12-01: it passes on taint-only runs, and
   every expected run must be present. See "The bella smoke's rule".)
4. P0 on the pod: setup, then every pod cell at smoke size. A real job runs only on a harness whose smoke passed
   (release 0.1's `need_smoke`).
5. **bella's start check (added during the run, 12-01 ≈ 11:45 EST, before any B cell; the foreman's call).** This
   is P3's lesson: a smoke on a stand-in model can't catch a fit failure on the real one. One normal job, after the
   smoke and on the same harness (one per harness), runs `bella.sh startcheck`. It starts every engine arm the B
   cells will start, on its real model, through the cell's own line in bella.sh (`cell()`, the same case branch
   the real cell runs). That covers:
   - B3a / B3b: gpt-oss-20b, Axon `AXON_GPU_EXPERTS=auto` and llama with its `--n-cpu-moe` ladder;
   - B4a (B4b until 12-01's first run; see below): the 30B, through gen30b.sh's own llama-bench ladder, warm-up and
     each Axon config's tg128;
   - B2, B1, B1x: the 7B q8 and f16 and Qwen3-8B q8 arms, axon-cram included, and each cell's Axon probe.

   Each engine starts in `start_engine`, the same function and the same arguments as in the cell (`--start-only`
   changes only what happens once the engine is up). Its warm-up and tokenization-check requests and one short
   request must answer. The job records which llama rung came up, Axon's expert placement (its `moe:` line), the KV
   size and the GPU memory in use, then stops the engine. Engines run one at a time. Claims: `--vram 11000`,
   `--ram 8000`, `--ws 18700`. Nothing is measured: no run file, no rule reads it.
   - **Pass:** every arm is up and the log has no failure line. Any arm that doesn't come up stops the lane before
     a B cell. The harness is then fixed, and the fixed harness gets a new smoke and a new start check.
   - **First run, 12-01 11:51–11:58, job 1201-114659-6c63 (harness a621027).** 19 of 21 arms came up:
     - gpt-oss-20b: Axon `auto` put 14 of 24 expert layers on the GPU (5.55 GiB); llama came up at `--n-cpu-moe
       14` in B3a and B3b.
     - The 30B: llama-bench came up at `-ncmoe 24`; Axon a8k put 23 of 48 expert layers on the GPU, a32k 15 of 48.
     - Every 7B / 8B arm came up.

     Two did not. Both were decided before any B cell ran:
     - **B2's llama.** Axon's 7B q8 pool was 178,496 tokens, so llama got `-c 163840 -np 5`. It ran out of CUDA
       memory on its first request (compute buffers on about 5 GB of q8 KV, beside the desktop). B1's board hit the
       same start in the same job, and release 0.1's board rule ("llama-server's own buffers may not fit next to
       Axon's KV budget: shrink it, say so": ×0.85 to 256 tokens, at most 3 starts) brought it up at `-c 131072 -np
       4`. cells.py, which B2 uses, had never been given that rule. **Clarification:** B2's llama takes the same rule
       as B1's. It applies to a dense model's llama only; a MoE keeps its `--n-cpu-moe` ladder as its only fit rule.
       The budget it ran at is recorded in each run's config and `kv_tokens`. The evictors stay sized for Axon's
       pool, so llama's smaller pool evicts at least as readily, and R2's eviction check still holds.
     - **B4b: NOT RUN (RAM).** Its row says it "runs only if it can be placed". Axon `--gpu-experts 0` on the 30B
       refused: "the CPU experts needs about 18.20 GiB of RAM (its repacked experts 16.70 GiB) and only 18.11 GiB
       is available". That is bella's MemAvailable with the owner's session up, and the session stays up at night
       too. An honest claim (≥ 19.5 GB of anonymous RAM) is never placed next to it. B4b feeds no rule, so it is
       not run: not shrunk to fewer CPU experts, not re-paired. It leaves the lane and the start check (`read.py
       NOT_RUN`), and the board records it. llama-bench `-ncmoe 48` came up; it runs from the mmap'd file, while
       Axon's all-CPU path holds a repacked copy. That footprint difference is the finding.
     - Each fix gets a new smoke and a new start check on the fixed harness before any B cell.

## Results

Pending. They go in `docs/results-multiuser.md` (the board: dated, hardware named, losses in bold) and are
summarized here with the job ids.
