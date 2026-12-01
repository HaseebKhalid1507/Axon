# Axon 0.1.0: release notes

> **Published 2026-12-01:** [v0.1.0](https://github.com/HaseebKhalid1507/Axon/releases/tag/v0.1.0). The
> release's notes are this page from "In one sentence" to the end of "Known limits": not this banner, not the
> maintainer's list at the end. Full list of changes: [CHANGELOG.md](../CHANGELOG.md).
>
> **2026-12-01: option 1 was taken.** `v0.1.0` is an annotated tag (object `c52f4c5`) on `b6223cb`, the date commit on
> this branch; step 3's merge of main is `a5ef4f9`. The record is in the log:
> [The tag (2026-12-01)](log/2026-11-14-release-0.1-prep.md#the-tag-2026-12-01).
>
> The release candidate is main `9f3630c`'s binary (2026-11-14), from the release workflow's dry run; the boards below
> ran on it. The dry run on main `1a1d751` (2026-11-17) built the same `axon`, byte for byte, and this PR's head is
> `1a1d751` plus docs and scripts. **Main has since merged four PRs that change `src/`:** #274 (`29fd8f8`, 2026-11-17:
> tool calls constrained by default in `axon serve`) and #280 (`87be6fb`, 2026-11-17: serve's flag parser and its
> `--help`; `src/serve.rs`, `src/cli.rs`, `src/sample.rs`). #278 (2026-11-28, `src/serve/responses.rs`) and #271
> (2026-11-30, gpt-oss experts on the GPU) merged before the tag too. So a tag on main's tip builds another `axon`.
> Two ways, the maintainer's call:
>
> - **Option 1: tag D, this branch's head.** Its `src/` is `1a1d751`'s, so the release is the measured binary;
>   everything main merged after `1a1d751` waits for the next release. In this order:
>   1. **D:** this branch's head once it has the date commit (the maintainer's list below, first item). The date
>      commit is `086b2bb`. A docs-only commit pushed on top of it moves D to the new head. Then
>      `git diff 1a1d751 D -- src/ Cargo.toml Cargo.lock .cargo .github/workflows/release.yml install.sh` must print
>      nothing.
>   2. **The tag:** `git tag -s v0.1.0 D && git push origin v0.1.0` (`git tag -a` if no signing key is set up, as on
>      2026-12-01). Its run builds the draft, and the hand checks start on it (releasing.md, "The boards' binary"
>      included). Step 3 doesn't wait for them; step 4 does.
>   3. **Only after the tag is pushed:** `git fetch origin` (in another clone, `git fetch origin tag v0.1.0` too),
>      then merge main into this branch locally (`git merge --no-commit origin/main`, not GitHub's "Update branch"
>      button, which makes the same silent misplacement), then fix CHANGELOG.md by hand and commit the merge with the
>      fix in it, so that no commit on the branch has the misplaced entries. **Every entry main gained after `1a1d751`
>      moves under `## Unreleased`**, in place of "Nothing yet.". On 2026-12-01 that was #271's, #278's, #280's and
>      #274's (#282 has no entry). Don't go by a list of PR numbers: #274's heading doesn't name #274. Then comes
>      `## [0.1.0] - <D's date>`, from #269's entry down, exactly as the tag has it. Git merges the two CHANGELOGs
>      without a conflict and puts those entries under `[0.1.0]`, so the hand fix is needed. Before the push, all
>      three of these must print nothing:
>
>      ```sh
>      # Unreleased holds exactly the entries main gained after 1a1d751
>      diff <(comm -13 <(git show 1a1d751:CHANGELOG.md | grep '^### ' | sort) \
>                      <(git show origin/main:CHANGELOG.md | grep '^### ' | sort)) \
>           <(sed -n '/^## Unreleased/,/^## \[0\.1\.0\]/p' CHANGELOG.md | grep '^### ' | sort)
>      # [0.1.0] to the end of the file is the tag's, byte for byte
>      diff <(git show v0.1.0:CHANGELOG.md | sed -n '/^## \[0\.1\.0\]/,$p') \
>           <(sed -n '/^## \[0\.1\.0\]/,$p' CHANGELOG.md)
>      # Unreleased's text is main's entries after 1a1d751, byte for byte (nothing lost or edited in the move)
>      first=$(git show 1a1d751:CHANGELOG.md | grep -m1 '^### ')
>      diff <(git show origin/main:CHANGELOG.md | awk -v f="$first" '$0 == f {exit} p; /^## Unreleased/ {p=1}') \
>           <(sed -n '/^## Unreleased/,/^## \[0\.1\.0\]/p' CHANGELOG.md | sed '1d;$d')
>      ```
>
>      If the first prints entries with `<`, they are still under `[0.1.0]`; with `>`, they aren't main's.
>      `git log --first-parent --oneline 1a1d751..origin/main` lists the PRs to look at. The first two catch
>      an entry in the wrong place; the third catches text lost or changed in the move (a body dropped under a
>      kept heading, a deleted bullet, a stray "Nothing yet."). It assumes main's new entries sit above
>      `1a1d751`'s first heading, as they do newest first; the first covers one inserted lower. By eye,
>      `git diff origin/main -- CHANGELOG.md` touches only the `## Unreleased` heading, the `[0.1.0]` heading and
>      intro above #269's entry, the #190 line and "Through #113" (+16/−6 on 2026-12-01). Push: the required
>      `check` then runs on the tree that will land (CI, below).
>   4. **Publish** with `scripts/release/publish.sh` once the hand checks pass. It doesn't need #270 merged:
>      `release.yml` and `publish.sh` don't require the tag on main.
>   5. **Then merge #270 with "Create a merge commit",** not a squash or a rebase: either would drop D from main's
>      history. Then `git merge-base --is-ancestor v0.1.0 origin/main` must succeed. Not before the publish: once
>      #270 merges, main's README says v0.1.0 is the first release install.sh installs, but a draft isn't
>      `releases/latest`, so install.sh finds nothing until the publish. And if a hand check fails, the tag is cut
>      again on a branch from D (releasing.md), and main would already describe a tag that no longer exists.
>
>   Merging main into this branch before the tag would bring main's later `src/` into the tag. After the tag,
>   it can't: the tag names D, and nothing merged later changes that. In this order, main's CHANGELOG is never
>   wrong, not even for one commit. The hand fix is a reviewable diff in this PR, and no admin push to main is
>   needed. Under option 1, read releasing.md this way:
>   - "main is green at the commit you tag" means green at `1a1d751` (CI, Nightly and the release dry run passed
>     there), whose `src/` D carries;
>   - "fix the problem and tag again" means fix it on a branch cut from D, never on main's tip, which would ship
>     everything merged after `1a1d751` with no board. A fix under `src/` changes the binary, so the board lines
>     then say "measured on the candidate `9f3630c`, not the release binary".
>
>   **CI:** a PR's `check` doesn't build the PR's head. It builds GitHub's trial merge of the head into main
>   (`refs/pull/270/merge`), with main as it was at the push. Main's protection doesn't require a PR to be up to
>   date (`strict` is off), so the merge button doesn't ask for a new run when main moves. For example, `7318e9a`'s
>   green runs (44183537495, 44183537585) built `9ca3dfe`, which is `7318e9a` merged into `29fd8f8`: neither the head
>   nor today's main. Step 3's push gives `check` the tree that lands.
> - **Option 2: tag main's tip after #270 merges.** 0.1.0 then has everything merged after `1a1d751` (#274, #280,
>   likely #278). Because #274 makes constrained tool calls default-on, on Qwen3 too, this page needs four edits
>   before the tag, and each later PR's entry has to be read against "What it is" and "Known limits":
>   1. the board lines say "measured on the candidate `9f3630c`, not the release binary" (releasing.md, "The
>      boards' binary");
>   2. "What it is": the constrained tool calls line says on by default in `axon serve`, on Qwen2.5 and Qwen3
>      (`--no-constrain` or `AXON_CONSTRAIN=0` turns it off; #264, #274);
>   3. "Known limits": constrained decoding covers Hermes tool calls on Qwen2.5 and Qwen3, on by default;
>   4. CHANGELOG.md: every entry main gained after `1a1d751` stays under `[0.1.0]` (where the merge puts it), and
>      the section's intro says what the tag holds: main's tip, with those PRs, whose `axon` isn't `9f3630c`'s.
>
>   The boards didn't exercise #274: their requests carry no tools, and #274 changes what a request with tools gets
>   (and nothing under `src/cuda/`) ([log](log/2026-11-14-release-0.1-prep.md#results)).
>
> **The candidate's bytes are kept.** The GitHub artifact the notes cite (`axon-x86_64-linux`, 14139947495, from run
> 43657907368) expires 2026-11-29 01:04 UTC. Copies are in `~/Jawz/backups/axon-rel01-rc-2c19415b/`, on avante
> and on bella: its tarball (SHA-256 `343cbbd5…`), install.sh, and the tarball's `axon` (`2c19415b…`), each with
> its `.sha256` file. On avante, `gh-artifact-14139947495/` also holds the artifact as downloaded, unzipped. Both
> copies were checked against both SHA-256s on 2026-11-28. releasing.md's "The boards' binary" needs only the
> SHA-256, so it holds either way.

## In one sentence

One Linux x86-64 binary, installed with one command, that runs GGUF models on the CPU or on an NVIDIA GPU with only
the driver, serves them OpenAI-style to coding agents, and gives the same output bits however it batches, drafts or
reuses a cache (except under `--numerics fast`, and on a CPU/GPU split that streams its prefill, which is on by
default when a model doesn't fit the GPU: [The contract](#the-contract)). The numbers below are each tied to a date,
a commit and a GPU; none of the older ones were re-run on the candidate.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/HaseebKhalid1507/Axon/main/install.sh | sh
axon pull qwen2.5-coder-7b              # axon pull --list: the names
axon chat qwen2.5-coder-7b --device cuda       # an NVIDIA GPU; without --device cuda, the CPU
axon serve qwen2.5-coder-7b --device cuda --port 8080
```

- **What it installs:** `axon` in `~/.local/bin` and the license notices in `~/.local/share/doc/axon`, from the
  latest GitHub release, after checking the tarball's SHA-256 against the release's `.sha256`. Run again, it
  changes nothing unless the release's binary differs ([usage.md](usage.md#install-a-release-linux-x86-64)).
- **What it needs:** Linux x86-64 with glibc 2.28 or newer (RHEL 8, Debian 10, Ubuntu 20.04). For `--device cuda`,
  only the NVIDIA driver, R580 or newer (CUDA 13); no CUDA toolkit. Without a GPU it runs on the CPU.
- **From source:** `cargo build --release` (Rust 1.89 or newer, Cargo.toml's `rust-version`; CI builds with 1.95.0).
  A source build has no precompiled kernels: on the GPU it compiles them with NVRTC (`libnvrtc.so`, from a CUDA
  toolkit) on first use ([models.md](models.md#nvidia-gpus)).

## What it is

LLM inference written from scratch in Rust for the CPU and NVIDIA GPUs: one binary, no Python, no ggml, no BLAS,
nothing CUDA needed to build. Its CUDA C++ kernels are launched through the driver API. A release binary carries
them precompiled; a source build compiles them with NVRTC.

- **Models:** Qwen2 / Qwen2.5, Qwen3, Llama 3.x, Mistral 7B, Gemma 3 1B/4B (dense, CPU and CUDA); qwen3moe,
  gpt-oss-20b and DeepSeek V2/V3 / Kimi K2 / Moonlight architectures (attention on the GPU, routed experts on the
  CPU; for qwen3moe and deepseek2, `--gpu-experts N|auto` keeps them resident on the GPU, opt-in: #127, #146;
  gpt-oss's stay on the CPU, since its expert biases and MXFP4 experts aren't supported there yet). Hugging Face
  safetensors (CPU), and FP8 checkpoints (RedHatAI's `*-FP8-dynamic`, as Q8_0 by default, #177). Quantizations
  from Q2_K to F32, plus MXFP4 and IQ4_NL ([models.md](models.md)).
- **GPUs:** sm_61 to sm_120 (sm_61 and sm_70 with a CUDA 12 toolkit's NVRTC: Known limits), Hopper wgmma/TMA
  prefill, CPU/GPU split, multi-GPU pipeline, 8-bit KV.
- **Commands:** `info`, `gen`, `logits`, `chat` (with exact session save/restore), `serve`, `pull` and `kernels`.
- **`axon serve`:** OpenAI chat and completions, `/v1/responses` and the ollama API; continuous batching, chunked
  prefill, a paged KV cache, metrics ([serving.md](serving.md)). For agents:
  - **tool calls** on Qwen2.5 and Qwen3 (Hermes), Llama 3.1/3.2 and gpt-oss (harmony), with prompts from each
    GGUF's own chat template, token for token (#246); other chat formats answer a tool request with a 400. Calls
    stream as they are generated (#260; `AXON_TOOL_STREAM=0` sends each call whole);
  - **shared prefix pages, on by default** (#228): requests with a common prompt prefix share its KV pages, same
    bits; `AXON_SHARE_KV=0` turns them off. Under `--numerics fast` (so under `--datacenter`) they are off unless
    `AXON_SHARE_KV=1`;
  - **a KV RAM tier**, opt-in (`--cache-ram BYTES|auto`, #166, #201, #226): pages the GPU evicts go to RAM, and an
    evicted session resumes from there instead of prefilling again;
  - **constrained tool calls**, opt-in (`AXON_CONSTRAIN=1`, #264): on Qwen2.5-family models a tool call is held to
    valid JSON.
- **The GPU with only the driver** (#227): the release binary carries its kernels precompiled for sm_75, sm_80,
  sm_86, sm_89, sm_90/sm_90a and sm_120 (RTX 20/30/40/50, A100, H100), plus PTX that the driver compiles for newer
  GPUs. They are NVRTC 13.4.92's output for the same source: the same code a run-time compile with that NVRTC
  gives (other NVRTC versions were measured identical on sm_89 only; [models.md](models.md#nvidia-gpus)), and
  nothing compiles on first run. `axon kernels list` says where this GPU's kernels come from.
- **`axon pull NAME | OWNER/REPO/FILE.gguf`** (#231): GGUFs from Hugging Face, resumable, checked against their
  SHA-256 before they are moved into the models directory (`~/.local/share/axon/models`). About ten names for local
  coding agents (`axon pull --list`), each a file at a pinned commit; `gen`, `chat`, `serve` and `info` take the
  name where they took a path.
- **A library:** `axon::load`, `Backend::new`, `Tokenizer`, the `Lm` trait, `axon::generate` (greedy, with
  optional lossless drafting; sampling stays the CLI's) and `axon::serve` let a Rust program run a model in-process
  ([examples/embed.rs](../examples/embed.rs)). Not yet hardened for embedders: see Known limits.

## The contract

Decode == batched prefill == speculative verify, bit for bit, on each device; reusing a cache (and, since #228, a
shared prefix page) == a fresh prefill; greedy output doesn't change with drafting, batching or prompt chunking.
Every response carries a `system_fingerprint` of what decides its bits ([docs/determinism.md](determinism.md)). Two
exceptions. `--numerics fast` (opt-in) trades this for tolerance and has its own fingerprint. A CPU/GPU split that
streams its CPU layers for prefill (on by default when there's VRAM for it; `AXON_STREAM=0` turns it off) runs a
prompt of 32 tokens or more down another path than a shorter one, so there decode and prefill, or a cached prefix
and a fresh prefill, can differ; its fingerprint says it streams. The tests and the md5 gates check the bits;
correctness is checked against three independent oracles (gguf-py, Hugging Face's tokenizer, Ollama's greedy
output).

## Numbers, honestly

Each line names its date, its commit and its GPU. None of the older boards were re-run on the candidate; the two
boards on `9f3630c` are below them.

- **Single stream, RunPod, main `7f42c02` (2026-10-18):** ahead of llama.cpp (master `ff5a233`) and ollama 0.40.6
  in all 45 cells (RTX 4090, RTX 5090, H100 SXM; Qwen2.5 0.5B–7B and Qwen3 8B Q4_K_M; pp560 / pp2100 / tg128). The
  thinnest margins are +3 %: 7B and Qwen3 8B decode on the 4090 (186 vs 181 and 170 vs 165 tok/s).
  [results.md](results.md#gpu-runpod-rtx-4090--rtx-5090--h100-sxm-main-7f42c02-2026-10-18-1411--1508). That is
  parity with a small lead, and both engines have moved since. llama.cpp ran as `llama-bench -ngl 99 -r 1` at its
  defaults (`-ub 512`, flash attention at its default); the board on `9f3630c` gives it `-fa 1` and its best of
  `-ub 512` and `4096`, so the two can disagree.
- **Serving on an H100 SXM, main `c15c90e` (2026-10-19)** (Qwen2.5-7B, against vLLM 0.32.0 and SGLang 0.5.22 with
  AWQ and FP8; *mix* = chat plus 2k–7.6k-token prompts, *classic* = 519-token prompts, 512 out):
  - level with SGLang-AWQ at one stream (*mix* C = 1: 287 vs 284 tok/s, inside one pod's uncertainty), ahead of
    vLLM-AWQ (235); ITL p99 lowest of the five at C = 1 on both workloads;
  - ITL p99 lowest at *mix* C = 128 only (77.5 ms vs 126–320 ms): Axon's steps there are slow but even;
  - ITL p99 **highest** of the five on *classic* from C = 8 up (C = 128: 62.0 vs 20.2–39.7 ms) and on *mix* at
    C = 8 (58.2 vs 7.6–10.7 ms); second at *mix* C = 32 and 64;
  - aggregate throughput **2.0–3.8× behind on *mix* and 1.8–3.2× on *classic* at C = 128** (*mix* 1,868 vs
    3,770–7,146 tok/s), behind at every C ≥ 8, with worse TPOT and TTFT p99 at C ≥ 32;
  - cold start 1.0 s with its kernel cache compiled ahead and copied to the pod, vs 42–71 s.

  At `c15c90e` Axon had no FP8 path, so the rows run different weights; FP8 checkpoints load since #177, as Q8_0
  by default, and this board wasn't re-run. [results.md](results.md#serving-runpod-h100-sxm-main-c15c90e-2026-10-19).
  This tier is [shelved](roadmap.md#shelved-for-now).
- **Agent replay, bella (RTX 5070 Ti Laptop), main `d8a296c` (2026-10-27):** a 10-minute window of agent traffic
  (20 sessions, prompts p50 17.2k tokens, scaled to 0.15× and clipped at 32k), Qwen2.5-7B Q4_K_M, f16 KV, against
  llama-server `4413a19`: turn TTFT p50 0.122 vs 1.06 s, ITL p99 119 vs 611 ms. llama-server was configured by
  Axon's side; it re-prefilled 1.9 % of its prompt tokens, Axon 10.3 %. [log](log/2026-10-27-agent-replay.md).
  **Superseded** as the current agent number by the board below (RTX 4090, llama-server's best of seven
  configurations: R = 2.35×). This line stays as bella's, dated.
- **The boards on `9f3630c`'s binary (`2c19415b…`), RunPod secure RTX 4090, 24 GB, driver 595.112.07
  (2026-11-17)**. Run with its kernel pack only (NVRTC refused) and the sm_89 cubins loaded; roadmap week 1, item 7.
  The rules were written down before any board ran ([log](log/2026-11-14-release-0.1-prep.md): the protocol,
  amendments 2 and 3, every table, and every job's log). The boards moved off bella before any board there gave a
  valid result, because its desktop's GPU load tainted the runs. That data was set aside: not read under the rule,
  though its sweep numbers were seen (amendment 2; the log compares them with these). No run on the pod was tainted.
  - *Single stream* (job `1117-122831-e30e`): axon vs llama-bench, upstream's official build of llama.cpp master
    (b12387, 2026-11-14) and `4413a19` (the weekly pod board's sm_89 build). The protocol is the weekly pod board's,
    with the run order rotated by round. Each cell is read against the faster build at its best ubatch (`-ub 512` or
    `4096`, `-fa 1`); it is ahead or behind only past 2 % with the rounds' ranges apart.
    - **Ahead in all 15 cells** (Qwen2.5 0.5B / 1.5B / 3B / 7B and Qwen3 8B, Q4_K_M; pp560 / pp2100 / tg128); none
      level, none behind.
    - Thinnest: 7B tg128 +2.4 % (186.0 vs 181.6 tok/s, b12387), Qwen3 8B tg128 +2.8 % (169.7 vs 165.1), 3B tg128
      +7.3 %.
    - Prefill +17.0 % to +64.6 %.

    Decode on the 7B and 8B is a small lead, as on 10-18.
  - *Agent replay:* the cell above (its trace window, scale, clip, model and f16 KV). The KV budget is axon's paged
    pool on 24 GB, 338,432 tokens.
    - **llama-server's pick:** first, seven configurations chosen to favor it, from llama.cpp's source (one round
      each). The pick, the lowest turn TTFT p50, was b12387 with `--no-cache-idle-slots -ub 2048`: 0.133 s. At the
      board's defaults it was 0.951 s (`4413a19`) and 1.01 s (b12387).
    - **The board:** axon vs that pick, 3 rounds, every run clean, the engine order alternating. **Axon leads on turn
      TTFT by R = 2.35×**: the ratio of the medians, as the rule was written (turn TTFT p50 0.06 vs 0.141 s). The
      rounds' ratios were 2.09, 2.20 and 2.35 (median 2.20); both medians fall in the third round, which ran on a
      second pod instance, so R is that round's ratio, the highest. ITL p99 10.79 vs 13.91 ms (medians).
    - **llama-server's KV: 8 slots instead of 10** (262,144 tokens; −20 % against the 327,680 of the board's defaults).
      With `-ub 2048` its compute buffer didn't fit beside 10 slots' KV on 24 GB, and the board's start rule cut the
      budget by 15 %, which leaves 8; 9 would likely have fit. The cut doesn't carry R: in the sweep, the two
      no-idle-slot arms with 10 slots weren't faster (0.145 and 0.137 s vs 0.133 s).
    - **At 4× speed** (reported, not read; it overloads both): R = 2.66×, ITL p99 79.12 vs 541.6 ms.
    - **Against 10-27's 8.7× (llama-server at its defaults):** the defaults save and clear every idle slot. In the
      sweep, turning that off alone (`--no-cache-idle-slots`) took llama-server from 1.01 to 0.145 s.
    - Jobs: `1117-123613-a678` through `1117-140826-1ece` (the sweep), `1117-142129-f90f`, `1117-145256-6869`,
      `1117-152243-2ac9` (the board).

## Known limits

- **Throughput at high concurrency on datacenter GPUs** (above); that tier is shelved.
- **Mixture-of-experts models:** routed experts run on the CPU unless `--gpu-experts` keeps them on the GPU
  (opt-in, qwen3moe and deepseek2; gpt-oss's experts always run on the CPU); `axon serve` runs one request at a
  time for them, without paged KV, shared pages or the RAM tier; no CPU/GPU layer split, multi-GPU or MoE draft
  model. gpt-oss-20b prefills at 0.27× llama.cpp, both with its experts on the CPU (`-ot exps=CPU` for llama.cpp;
  bella, #98, 2026-10-19).
- **Structured output:** `response_format` JSON is refused with a 400 (#116); constrained decoding covers only
  Hermes tool calls on Qwen2.5-family models, opt-in.
- **Gemma 3** on the GPU must fit whole; 27B is refused.
- **Platforms:** the release binary is Linux x86-64 only. CUDA is Linux only. Built and tested on x86-64 Linux
  only (scalar, AVX2 and AVX-VNNI kernels picked at run time); other targets have scalar code paths but no CI. Not
  in 0.1: Windows, vision, embeddings, auto-update, signing.
- **GPUs the precompiled kernels don't cover:** data-center Blackwell (B200/B300: sm_100, sm_103), Volta and
  Pascal, and drivers before R580, need NVRTC from a CUDA toolkit, as a source build does (Volta and Pascal a CUDA
  12 one). Without one, `--device cuda` stops with the reason; it never falls back to the CPU silently.
- **The release isn't signed.** `install.sh` checks the tarball against the release's own `.sha256`: that catches a
  broken download, not a release replaced by someone with push access.
- **The library API is 0.x, small, and not hardened for embedders**
  ([#118](https://github.com/HaseebKhalid1507/Axon/issues/118)): library calls print notes to stderr; engine
  tuning variables (`AXON_*`) are read inside library calls, some once at first use and others at every `load` /
  `Backend::new`, so changing them between loads changes behaviour; `AXON_GPUS` is the only way to pick a GPU; the
  f16/f32 KV choice is process-wide; drafting is refused on a split with `AXON_STREAM_DECODE=1`; each CUDA
  `Backend::new` leaks its context and kernels; `axon::serve` exits the process on a usage error (2) or an engine
  failure (70); `generate` is greedy only.
- **One maintainer, no external users yet:** please open issues.

## For the maintainer (not done by this PR)

The procedure, its checks and what each refusal means: [releasing.md](releasing.md).

- [x] Before the tag, one docs-only commit (`086b2bb`; D in the banner is the branch's head from it on). It puts the
      date in place of `unreleased` in CHANGELOG.md's `## [0.1.0]` heading, and drops the pending-tag wording from the
      five lines that have it: README.md (two), usage.md, START-HERE.md and roadmap.md. releasing.md's "Before the
      tag" has the grep that finds exactly those lines. The tarball ships README.md, so the tag's copy must already
      read as released. The binary doesn't change (nothing under `src/` includes a doc): `git diff 1a1d751 D -- src/
      Cargo.toml Cargo.lock .cargo .github/workflows/release.yml install.sh` prints nothing.
- [x] Tag the commit: `git tag -s v0.1.0 <sha> && git push origin v0.1.0`. The tag's run builds the tarball and
      makes a draft release titled "Axon v0.1.0 (checked; publish with scripts/release/publish.sh)" once the tag
      still names its commit. Done 2026-12-01 on `b6223cb`, annotated and unsigned (`git tag -a`: no signing key
      on the maintainer's machine); run 46589838829 made the draft.
- [x] Option 1, after the tag is pushed: merge main into this branch locally and, by hand, move every entry main
      gained after `1a1d751` under `Unreleased`. The banner's three `diff`s must print nothing. Then push (the
      banner, step 3). Done in `a5ef4f9`: #271's, #278's, #280's and #274's entries; the three print nothing.
- [ ] After the publish, merge #270 with a merge commit (the banner, step 5).
- [x] `scripts/release/publish.sh --check v0.1.0`: it prints the tarball's SHA-256. Then the hand checks in
      releasing.md (pack bytes, md5 gate, a clean machine) on the draft's own tarball. 2026-12-01: `6678e315…`;
      install.sh and the pack's load on an sm_89 GPU checked; the pack bytes, the md5 gate and the clean machine
      not run ([log](log/2026-11-14-release-0.1-prep.md#the-tag-2026-12-01)).
- [x] The draft tarball's `axon` has the SHA-256 the boards measured, `2c19415bf329b30f…` (releasing.md, "The
      boards' binary"). If not, the board lines say "measured on the candidate `9f3630c`, not the release binary".
      It does: `cmp`-identical to the kept copy.
- [x] The draft's notes: this page from "In one sentence" to the end of "Known limits" (not the banner, not this
      list), with no `<sb>`, `<sweep>`, `<board>` or "Pending" left in it, keeping the job's "SHA-256 of the
      tarball: …" and "Built from commit …" lines, each exactly once, and the title. A board with no reading by
      the tag (its queue still running, no untainted run, NO_VERDICT) doesn't hold the tag: its sub-bullet goes,
      and the bullet says which board wasn't measured on the candidate and why, in one line. The 10-27 agent line
      then stands as written, its caveat included. Nothing from the failed 11-15 run is cited.
- [x] Publish: `scripts/release/publish.sh v0.1.0 <SHA-256>`, with the SHA-256 written next to the checks. Done
      2026-12-01, 07:23 UTC (`6678e315…`); `curl … main/install.sh | sh` installs v0.1.0, `axon` `2c19415b…`.
- [ ] No `cargo publish` under the name `axon`: it's taken on crates.io (aep/axon); pick a package name first
      (`[lib] name = "axon"` can stay).
