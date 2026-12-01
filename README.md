<!-- banner: Haseeb hosts media -->
<h1 align="center">Axon</h1>
<h3 align="center">Local LLM inference from scratch in Rust, on the CPU and on NVIDIA GPUs</h3>
<p align="center">
  <a href="https://github.com/HaseebKhalid1507/Axon/actions/workflows/ci.yml"><img src="https://github.com/HaseebKhalid1507/Axon/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/HaseebKhalid1507/Axon/releases/latest"><img src="https://img.shields.io/github/v/release/HaseebKhalid1507/Axon?color=orange" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
</p>
<p align="center">
  One binary that runs Qwen, Llama, Gemma and gpt-oss on your CPU or NVIDIA GPU, and serves them to your agents.<br>
  <b>Mission:</b> Axon is for everyone, the standard for running local AI, by making inference cheap and fast.
</p>

---

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/HaseebKhalid1507/Axon/main/install.sh | sh
```

It needs x86-64 Linux, and for the GPU only the NVIDIA driver, R580 or newer. It installs the latest release, v0.1.0;
what's marked *main only* below isn't in it. [Older drivers, other GPUs](docs/usage.md#install-a-release-linux-x86-64).

<details>
<summary>From source</summary>

```bash
git clone https://github.com/HaseebKhalid1507/Axon.git && cd Axon
cargo build --release          # ./target/release/axon; Rust 1.89+, nothing CUDA needed to build
```

A main build has the *main only* features and compiles GPU kernels at run time ([details](docs/models.md#nvidia-gpus)).
</details>

## Quick start

```bash
axon pull qwen2.5-0.5b         # 0.49 GB; axon pull --list names the others, or pull any OWNER/REPO/FILE.gguf
axon gen qwen2.5-0.5b "The capital of France is" -n 32 --device cuda     # leave out --device for the CPU
axon chat qwen2.5-0.5b
axon serve qwen2.5-0.5b --device cuda --port 8080   # then, from another shell, any OpenAI or ollama client:
curl -N localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi!"}],"stream":true}'
```

## What it does

- **CPU and GPU, one binary.** x86-64 CPUs, NVIDIA GPUs, or a model split across both. [More](docs/models.md#hardware)
- **Models.** Qwen2.5, Qwen3, Llama 3, Gemma 3, gpt-oss, Qwen3-30B-A3B, Moonlight. [More](docs/models.md#architectures)
- **`axon serve`.** OpenAI and ollama APIs, streamed tool calls, continuous batching. [More](docs/serving.md)
- **Constrained tool calls.** On Qwen2.5 and Qwen3, a call is JSON naming an offered tool, by default (*main only*);
  v0.1.0 has an opt-in, JSON-only version (`AXON_CONSTRAIN=1`, Qwen2.5). [More](docs/serving.md#tool-calling)
- **Sessions, drafting.** Resume a chat from saved KV; lossless speculative decoding. [More](docs/usage.md#generation)
- **RAM checked first.** A load that won't fit in RAM is refused, with the numbers. [More](docs/usage.md#memory-limits)
- **A library too.** Load and run a model in-process from Rust. [More](docs/library.md)

## Works with

`axon serve` speaks the APIs these already use, and each has been run against it: the `openai` and `ollama` Python
libraries, the `ollama` CLI, **codex** (0.169's goal tool needs #278, *main only*), **opencode**, **pi**, **crush** and
**Synaps** (gpt-oss-20b, with tool calls). [Setup](docs/serving.md#the-responses-api-and-the-ollama-api).

## Benchmarks

**On the v0.1.0 binary** (RunPod RTX 4090, 2026-11-17, pre-registered, no run tainted): ahead of llama.cpp at its best
in all 15 single-stream cells (Qwen2.5 0.5B–7B, Qwen3 8B), by +2.4 % (7B decode) to +64.6 %. Replaying agent traffic
on Qwen2.5-7B, turn TTFT p50: 0.06 s vs 0.141 s for a tuned llama-server. [More](docs/release-0.1.md#numbers-honestly)

Older boards, more models, and ollama (tok/s, medians, RunPod RTX 4090 unless marked; **bold**: Axon is behind):

| model | prompt: Axon / llama.cpp / ollama | decode (tg128): Axon / llama.cpp / ollama |
|---|---|---|
| Qwen2.5-0.5B | pp2100: 111,300 / 62,816 / 51,584 (1.77×) | 1,042 / 875 / 671 (1.19×) |
| Qwen2.5-7B | pp2100: 13,632 / 12,064 / 11,655 (1.13×) | 186 / 181 / 167 (1.03×) |
| Qwen3-8B | pp2100: 12,450 / 11,710 / 11,340 (1.06×) | 170 / 165 / 153 (1.03×) |
| Gemma 3 4B | pp2100: 8,782 / 17,920 / – (**0.49×**) | – |
| Qwen3-30B-A3B (MoE) | pp2100: 12,212 / 9,289 / – (1.31×) | 219.7 / 252.5 / – (**0.87×**) |
| Moonlight-16B-A3B (MoE) | pp2100: 7,004 / 12,272 / – (**0.57×**) | 272.9 / 285.5 / – (**0.96×**) |
| gpt-oss-20b (MoE) † | pp512: 265 / 995 / – (**0.27×**) | 46.6 / 23.4 / – (1.99×) |

Ratios are Axon / llama.cpp. Dense rows: 2026-10-18, main `7f42c02`, llama.cpp `ff5a233` as `llama-bench -ngl 99 -r 1`
at its defaults (`-ub 512`), ollama 0.40.6. Gemma: #35's run, 10-16. MoE rows: 10-26, llama.cpp `4413a19`, every
expert on the GPU; #154 has since brought the 30B's decode to 0.95×. † A laptop RTX 5070 Ti, 10-18 (#98), experts on
the CPU for both engines, Axon's prompt 486 tokens; gpt-oss's experts on the GPU (#271) are *main only*, not measured
clean yet. Method, caveats, every known loss: [docs/results.md](docs/results.md#known-losses-and-gaps-as-of-3014eeb).

**Behind on serving many users:** from 8 concurrent requests up, vLLM and SGLang lead, with 1.8–3.8× Axon's tokens
at 128 (H100 SXM, Qwen2.5-7B, 10-19; [board](docs/results.md#serving-runpod-h100-sxm-main-c15c90e-2026-10-19)).

## Why Axon

- **Cheap means every machine counts.** The CPU and consumer GPUs are first-class targets, not fallbacks.
- **Reproducible bits.** Batching, chunking and drafting don't change a reply, by default. [More](docs/determinism.md)
- **Measured in the open.** Every number has a date and hardware, and the losses are [written down](docs/results.md).

**Not for you if:**
- you serve many concurrent users. Use vLLM or SGLang: they lead there ([Benchmarks](#benchmarks)).
- you need tensor parallel, batched MoE serving, or a model outside the families above.
- you're on macOS, Windows or an AMD GPU. Axon is Linux x86-64 and NVIDIA for now.
- you want a settled tool. Axon is 0.x, has one maintainer and no external users yet.

## Commands

| Command | What it does |
|---|---|
| `axon pull <name>` | Download a GGUF from Hugging Face, checked against its SHA-256 |
| `axon info <model>` | Print a summary of the model and exit |
| `axon gen <model> "<prompt>"` | Generate, greedy unless `--temp` > 0 |
| `axon chat <model>` | Talk to an instruct model in the terminal; `--session FILE` keeps the conversation |
| `axon serve <model>` | The HTTP server: the OpenAI and ollama APIs |
| `axon logits <model> "<prompt>"` | The top-K next-token logits after the prompt |
| `axon kernels list` | The precompiled GPU kernels, and where this GPU's come from |

## Docs

- **New here?** [docs/START-HERE.md](docs/START-HERE.md): what's on main, the design contract, a map of the source.
- **Use it:** [usage and every flag](docs/usage.md), [models and hardware](docs/models.md), [serving](docs/serving.md),
  [routes and fields](docs/serve-apis.md), [environment variables](docs/environment.md), [the library](docs/library.md).
- **How it works:** [overview](docs/how-it-works.md), [determinism](docs/determinism.md),
  [long context](docs/long-context.md), [design notes](docs/design/).
- **Numbers:** [results](docs/results.md), [GPU boards](docs/benchmarks-gpu.md), [CPU boards](BENCH.md),
  [0.1.0 release notes](docs/release-0.1.md), [rejected experiments](docs/experiments-rejected.md).
- **The project:** [roadmap](docs/roadmap.md), [methodology](docs/methodology.md), [history](docs/history.md),
  [testing](docs/testing.md), [hardening](docs/hardening.md), the [CHANGELOG](CHANGELOG.md).

## Contributing

People and their AI agents are welcome to contribute; the work queue is the issue board. Read [AGENTS.md](AGENTS.md)
first (claiming an `agent-ready` issue, the hard rules, a PR's evidence), then [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
cargo build && cargo test      # the model tests need the GGUFs listed in CONTRIBUTING.md
AXON_SKIP_MODEL_TESTS=1 AXON_SKIP_GPU_TESTS=1 cargo test     # or skip them
```

## License

MIT, see [LICENSE](LICENSE). Parts of the kernels and the tokenizer follow llama.cpp/ggml (MIT); test fixtures
contain rows of Qwen2.5 weights (Apache-2.0). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
