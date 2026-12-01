# Many sessions, many users, bigger models: the baseline board (M0)

Where Axon stands on main **`c3bc90d`** (2026-12-01) for the plan's three tracks: one Synaps user's many sessions,
many users on one server, and models bigger than bella's VRAM. Every number here is **MEASURED** unless marked
otherwise. Methodology, cells and the decision rules were fixed before any job ran:
[`docs/log/2026-12-01-m0-baseline-board.md`](log/2026-12-01-m0-baseline-board.md) (commit 20a56c4, pushed
2026-12-01 06:03 EST). The rules are never edited after a run. Losses are in **bold**.

> **Status: RUNNING. No result yet.** This page fills in as the rounds land (`scripts/m0/read.py board --md`).

## Hardware and software

| | |
|---|---|
| bella | RTX 5070 Ti Laptop 12 GB (sm_120), 24 threads, 30 GB RAM; Haseeb's desktop, timing only in the owner-asleep window (axon-run `--timing bella`) |
| pod | RunPod RTX 4090 24 GB, secure cloud, one at a time |
| Axon | main `c3bc90d` (src = `ec49545`), binary sha256 `20c10fb4…` (the post-merge build) |
| llama.cpp | b12387, official CUDA 13.5 build; the 11-17 sweep's winner A3 (`--no-cache-idle-slots -ub 2048`, `-kvu --cache-reuse 256`) |
| vLLM / SGLang | 0.34.0 / 1.0.0 (fallback 0.5.23), Qwen2.5-7B-Instruct-AWQ `b2503754` |
| models | Qwen2.5-7B-Instruct Q4_K_M, Qwen3-8B Q4_K_M, gpt-oss-20b MXFP4, Qwen3-30B-A3B-Instruct-2507 Q4_K_M (GGUF sha256 = HF) |

## Verdicts

| rule | cell | decides | verdict |
|---|---|---|---|
| R1 | B3a gpt-oss switch, bella | M1 before / after M2 | pending |
| R2 | B2 synaps-4x8, 7B q8, bella | M2's scope, M4's place | pending |
| R3 | P1 classic C = 32, 4090 | Track U's first item | pending |
| R4 | P3 Qwen3-30B-A3B C = 8, 4090 | M3a in front of Track U | pending |
| R5 | B4a Qwen3-30B-A3B tg128, bella | U5's bella target, M7 vs M8 | pending |
| R6 | P2 agent-32k vs vLLM / SGLang, 4090 | M12's premise | pending |

## Recommendation

Pending.

## The cells

Pending: one section per cell (B1, B2, B3a, B3b, B4a, B4b, B1x, P1, P2, P3), each with its job ids, counted /
tainted / lost rounds, and its full table.
