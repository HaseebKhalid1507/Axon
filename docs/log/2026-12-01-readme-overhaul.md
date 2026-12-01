# README overhaul: a front page like SynapsCLI's, the detail in docs/ (docs only)

- Date: 2026-12-01. Branch: docs/readme-overhaul. Base: main 8cff6dd (v0.1.0 published). Status: open (PR #283).
- Pick: Haseeb, "overhaul the readme"; his standing feedback: read like SynapsCLI's README, not a research paper,
  with the detail in docs/.

## What changed

README.md only (207 → 155 lines). Header (title, tagline, CI / latest-release / license badges, pitch, mission;
`<!-- banner: Haseeb hosts media -->` where a banner goes, no images), Install, Quick start, What it does (8 short
bullets, each with a More link), Works with, Benchmarks, Why Axon with "Not for you if", Commands, Docs, Contributing,
License. The text that left the README already lives in the docs it links to; no doc was edited. Inbound anchors
(`usage.md` → `README.md#install`, `#quick-start`) are kept.

**Release vs main.** `install.sh` installs v0.1.0 (`b6223cb`, whose `src/` is `1a1d751`'s). What main has and
v0.1.0 doesn't is marked *main only*: constrained tool calls on by default (#274; v0.1.0's opt-in, JSON-only
`AXON_CONSTRAIN=1` is named too), codex 0.169's goal item (#278), gpt-oss experts on the GPU (#271, with its clean
4090 pod run). #280 (serve's
`--help`) isn't mentioned, so nothing claims it. The next release's notes should drop the five *main only* marks
(the tarball ships README.md: releasing.md).

## Where each number comes from

| README claim | source on main |
|---|---|
| v0.1.0 binary: 15/15 cells ahead, +2.4 % (7B tg128 186.0 vs 181.6) to +64.6 %, RTX 4090, 11-17 | release-0.1.md "Numbers, honestly"; log/2026-11-14-release-0.1-prep.md "Results" |
| agent replay turn TTFT p50 0.06 vs 0.141 s, llama-server's pick of seven | the same two |
| dense rows (0.5B, 7B, Qwen3 8B), 10-18, `7f42c02`, `ff5a233` `-r 1`, ollama 0.40.6 | benchmarks-gpu.md "RTX 4090" and "Method" |
| Gemma 3 4B pp2100 8,782 vs 17,920 (0.49×) | results.md "Known losses"; roadmap.md "Shelved" |
| Qwen3-30B-A3B, Moonlight rows, 10-26; 30B decode 0.95× after #154 | benchmarks-gpu.md MoE board; results.md; log/2026-10-26-moe-decode-step.md |
| gpt-oss-20b 265 vs 995 (0.27×), 46.6 vs 23.4, 486-token prompt, 10-18 | results.md "New models"; log/2026-10-18-gpt-oss-s1.md |
| H100 serving: 1.8–3.8× behind at C = 128, from C = 8 up, 10-19 | results.md "Serving: RunPod H100 SXM" |
| clients run against `axon serve` | serve-apis.md "Clients run against it"; log/2026-11-04-agent-harness-traces.md (crush); log/2026-10-20-gpt-oss-tools.md (Synaps) |
| `axon pull qwen2.5-0.5b`, 0.49 GB | `src/pull.rs` (491,400,032 bytes; in v0.1.0 too) |
| #271 (*main only*): pinned 17 / 14 resident layers, decode ×2.87 / ×2.07, prefill ×3.2–3.3 / ×2.3 vs CPU experts, 4090 pod, 11-30, clean; ratios don't carry over to bella | log/2026-11-14-oss-twin.md "Stage B timing at eea9d92" (job 1130-204519-26f7; base 94b6f09 = main 9f3630c plus the profiler) |
| 1.0 s start vs 42–71 s for vLLM / SGLang, H100, 10-19, kernels compiled ahead | results.md "Serving: RunPod H100 SXM" ("Ahead") |
| five crates; no ggml, BLAS or CUDA toolkit to build | Cargo.toml `[dependencies]`; AGENTS.md rule 4; how-it-works.md "Built from scratch" |

**Cut as unbacked:** the old table's Gemma 3 4B ollama cell (3,436) and its tg128 row (257 / 221 / 97). No doc on
main has them (only the README did, from #35's own run).

## How it was verified

| check | result |
|---|---|
| local links and `#fragments` against GitHub's heading slugs (fenced code skipped) | 43 / 43; a planted bad link, file and fragment: 3 / 3 caught |
| inbound: `docs/usage.md` → `README.md#install`, `#quick-start` | resolve |
| external: CI badge and page, `releases/latest`, shields badges, `install.sh` raw URL | 200; `releases/latest` → v0.1.0, badge says v0.1.0 |
| GitHub's markdown API (`gh api markdown`, gfm, repo context) | 10 h2s, 2 tables, `<details>` closes before Quick start, 5 *main only* |
| line width | prose ≤ 120 (the old README's max was 117); badge HTML and table rows excepted, as before |
| a README-dependent test | none: the accuracy tests read a frozen fixture since #36 |

## Lead review (round 1)

Applied in one commit: the benchmark table back to real columns (`model | test | Axon | llama.cpp | ollama |
Axon / llama.cpp`, two rows per model; Gemma 3 4B has one, its tg128 row being unbacked); the gpt-oss footnote's
"not measured clean yet", which #271's clean 4090 run (11-30) made false, replaced with that run's ratios and why
they don't carry over to bella; three cuts restored (the one-second start, almost no dependencies, Mistral and
GGUF / safetensors / FP8 in the models line). The README grows from 140 to 155 lines.

Round 2: the README names no internal hosts (the gpt-oss footnote said "bella" twice; it now says "that 12 GB
laptop" and "a RunPod RTX 4090"), and CHANGELOG's #271 entry points at the 11-30 clean 4090 run instead of "a clean
rerun is pending".
