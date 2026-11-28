# serve /v1/responses: codex's goal item is a tool message, not a 400  (PR #278)

- Date: 2026-11-17. Branch: fix/responses-no-call-id. Base: main 1a1d751; main 29fd8f8 merged in at 23337f4, main 87be6fb at f8b69e3. Status: open
- Pick / design: issue #273 (eval track, from #235's acceptance runs); the foreman's 11-17 ruling: take the issue's first
  suggestion, bug fix only.

## What changed
`src/serve/responses.rs`, `items()`: a `function_call_output` item without a `call_id` but with a non-empty `name`
string becomes a tool message with no `tool_call_id`: `{"role": "tool", "content": output}`. A `call_id` that is null
counts as absent.
- **No `tool_call_id`, not even the item's `id`.** At 7a6c175 the message took the item's `id` as its `tool_call_id`.
  That followed the issue's "a template that requires ids can get the item's id", as the foreman relayed it. shady's
  review (NIT) showed it was dead data, and misleading:
  - `tool_call_id` names the call a tool message answers, and the goal answers none.
  - No template in Axon reads the field (`tools::TMsg` has no id), and only the stored conversation kept it.
  - A template that does render call ids (Mistral's `[TOOL_RESULTS]`, for one) would emit a dangling id.

  43efbb3 drops it.
- With neither a `call_id` nor a `name`, the item is still a 400 (param `input`). The message now names both fields:
  "a function_call_output item needs a 'call_id' string (or a 'name', for an output that answers no call)".
- A `call_id` that is present but not a string, or an empty or non-string `name`, is still a 400.
- An item with a `call_id` string takes the same branch as before and gives the same message: role, `tool_call_id` =
  `call_id`, content, in that order. Its `name`, `id` and anything else are still not read.
- Docs: the module doc and `docs/serve-apis.md`'s `input` row.

## Why
codex 0.169 appends an item of its own to `input` after the model calls its `create_goal` tool:

```json
{"type":"function_call_output","id":"fco_01a1dd99-167a-7410-8a4c-4f7dea6c71f1","name":"goal_objective",
 "namespace":"agent","output":"Write unit tests for ledger/validate.py ...",
 "internal_chat_message_metadata_passthrough":{"turn_id":"01a1dd99-06d3-7f00-a2bf-319820b5dbd1","create_time":1794719159.9305158}}
```

It has no `call_id`. Axon answered with a 400, and codex ended the task with it. #273 has the counts: 1 to 4 of 14 tasks
per arm in jobs 1113-010041-0dce and 1114-192659-82f7. llama-server 4413a19 refuses the item as well
(`Cannot determine type of 'item'`).

Where the item sits: all 6 codex rollouts from #235's runs that carry it (Qwen2.5-7B, the llama and axon-constrain
arms) put it right after a `function_call_output`. One of them has it three times in a row, which is codex retrying
into the 400. Every one has the same six keys. So in every template the goal follows a tool call. For gpt-oss that
matters: Harmony names a tool message after the last assistant call (`functions.<name>`, as llama.cpp's gpt-oss
template does with `last_tool_call`), and refuses one with no call before it. The goal renders as
`functions.<the last call>`, which is the same rule chat completions follows.

## How it was verified
**At the merged head f8b69e3** (23337f4 with main 87be6fb merged in, i.e. #280: serve's flag parsing and help). Only
CHANGELOG conflicted. Against main 87be6fb this PR still changes `src/serve/responses.rs` alone among the sources. The
merge brings #280's `serve.rs`, `serve/tests.rs`, `cli.rs` and `sample.rs`, and leaves `responses.rs` as 23337f4 has it.

**A targeted regate, not the full suites** (the lead's ruling, 11-18). mergeready asks for the full gates again,
because main moved by 7 files. #280 and this PR share no code: #280 is serve's argument parser and `--help`, and this
PR is `/v1/responses`' input items. So the merged head runs the suites' `serve::` and `cli::` tests (231 of 1007,
`serve::responses::` among them) in both builds. 23337f4's full suites (below) already cover the rest of this PR's
code, and the merge didn't change it.

| gate | result | job ID / log |
|---|---|---|
| build: release bin, release and debug-assertion test bins (rustc, lib layout) | OK | bella `~/.cache/axon-eval/logs/buildall-f8b69e3.log` |
| clippy `-D warnings` (lib, tests, bin), rustfmt | clean | same log |
| `serve::` + `cli::`, debug-assertion build (jade, CPU; `AXON_SKIP_FP8_MODEL_TESTS=1`) | **PASS**: 226 passed, 0 failed, 5 ignored (3,544 s) | 1118-042944-671c |
| `serve::` + `cli::`, release build (jade, CPU; `AXON_SKIP_FP8_MODEL_TESTS=1`) | **PASS**: 226 passed, 0 failed, 5 ignored (1,248 s) | 1118-042945-4905 |
| `serve::tests::serve_gauges_settle_back_to_back` alone, 5 runs, debug-assertion build (`repeat.sh`, jade, CPU) | **PASS** 5/5, 29–32 s each, load average 1.3–6.7 | 1118-042940-a7c5 |
| codex over the wire, codex pinned to 0.169.0 (bella, CPU, no model) | dropped while queued on 11-28: it never started (bella held), and 67b4's capture replaces it (below) | 1117-104504-ed9d |
| `/v1/responses` e2e differential, main 87be6fb vs f8b69e3, **W1 required**, W1 = 67b4's capture (jade, CPU, 3 models) | 1128-160733-bf33 and 1128-161924-9264 FAILED on the harness (below). The third run was submitted on 11-28, and the lead merges only after it passes (its result is in the PR body) | 1128-160733-bf33; 1128-161924-9264 (`-r2`); the rerun 1128-165829-41dd (`eval-f8b69e3-resp-e2e-w1-r3`, `--expect '^RESP-E2E PASS .0 failures, W1 OK.'`, gatewatch `eval-f8b69e3-e2e-r3`) |
| mutants M1–M5, the candidate as control (`mutants.sh`, jade, CPU) | PASS at 23337f4; stands, since `responses.rs` and its tests are unchanged by the merge | 1117-192847-a771 |
| md5 of `gen` | not run: `gen` never reaches `responses.rs` | |

Gatewatch `eval-f8b69e3-gates` covers the targeted runs and the 5 runs. The wire check is still the job from before
both merges: it runs codex against a stub, with no Axon binary in it. Before queueing, on bella: the debug-assertion
build passed `serve::responses::`, `serve::tests::switches_` and `cli::tests::serve_help` (12 passed, fixture-only).

**W1 replays 67b4's capture, not ed9d's** (11-28, after Fable's ruling below). ed9d, the wire check rerun with codex
pinned to 0.169.0, sat unplaced behind bella's hold from 11-17 on, and the e2e was chained to it. It would only have
captured the same request again. `codex_wire.py` v1 (sha256 `a9fca0e6…`, the one 67b4 ran) differs from the pinned
script by the pin and its docstring alone, and 67b4's log names `codex codex-cli 0.169.0`, so 67b4 meets the pin.
`after_wire.sh 1117-100614-67b4 ~/.cache/axon-eval/wire-43efbb3 87be6fb f8b69e3` therefore submitted the e2e from
67b4's WIRE PASS, the way 0b4d was submitted on 11-17, and ed9d was dropped. The capture is bella
`~/.cache/axon-eval/wire-43efbb3/goal-request.json`, 41,498 B, sha256
`cf8ee076f17592ed3d79c9c140de2207c35f932002f30e20033cb8c5769dafa9`. The copies staged for the job hash the same as
the eval scratch's: the capture, `resp_e2e.py`, `resp_e2e.sh` (axon-podjob's `.podjob/` copy) and both binaries
(sha256s in the PR body). The e2e runs on jade's CPU, so bella's hold doesn't hold it up.

**The first e2e, bf33, failed on the harness, not on #278** (11-28, 37 failures). `resp_e2e.py` named the model
`"m"`, and W1 sent codex's `qwen2.5-7b`. serve, on main 87be6fb as on the candidate, answers a model it doesn't
serve with `404 model_not_found` (serve.rs:3324). Its failure list holds nothing else:
- **A1–A6 and A8:** 404 on both, 24 cells.
- **B1–B4 and W1:** 400 on main (`needs a 'call_id' string`), 404 on the candidate, 13 cells. On that route, once
  the body parses, the 404 can only be the model's: `responses.rs` has none of its own. So the candidate's parse took
  the goal item every time.
- **A7 and C1:** 400 on both, OK, 6 cells.

`resp_e2e.py` now reads each server's id from `/v1/models` (the gguf's stem). Every request it builds names that id,
and W1 splices it into codex's bytes in place, as a third value. Main and the candidate load the same gguf, so the A
cells still compare like with like. Before resubmitting, a stub server saw all 64 requests of a two-model dry run
name the id it served. The rerun is 1128-161924-9264 (`resp_e2e.py` sha256 in the PR body; the old script is kept
as `resp_e2e.py.v3`).

**The second e2e, 9264, failed 2 rows, both on the harness** (11-28). W1 was OK, and so was every other row on all
three models.
- **Qwen3-0.6B, B3 (the goal, streamed): "stream's completed differs from the whole answer".** The stream was right.
  Qwen3's 40 tokens are all reasoning, so `max_output_tokens` cuts the reply off, and a cut-off stream ends with
  `response.incomplete`, not `response.completed` (`responses.rs:1219` sends `response.{status}`; OpenAI's events, as
  the module doc says). B3 looked for `response.completed` only, found none, and printed that message. Probe
  1128-165141-351e (jade, CPU, `probe_b3.py`, both binaries) sent the goal item with a `call_id` added, which main
  accepts with the same `GenReq`. On main and on the candidate the twin's stream ends with one `response.incomplete`
  and no `response.completed`. Its response equals the whole answer except `cached_tokens` (0 on the server's first
  request, 277 once the prefix is cached). Main's twin stream equals the candidate's, event for event, and the
  candidate's goal stream equals its twin stream, event for event. A2, with no goal, does the same on both. So this
  isn't #278's, and it isn't a bug on main either.
- **Llama-3.2-1B, A4 (two calls, one output as text parts): 400 on both**, with the same body: `Llama 3.1 takes one
  tool call per assistant message`, param `messages`. That refusal comes from `tools.rs:1137`, which renders Llama 3.1
  as its template does (one call per assistant message) after `responses.rs` has built the messages. `src/` differs
  from main in `responses.rs` only. The harness required a 200 for every A row, and this one can't be 200 on Llama.

`resp_e2e.py` now does four things differently (sha256 in the PR body; 9264's script is kept as `resp_e2e.py.v4`):
- **B3** needs exactly one terminal event, the one the whole answer's status names (`response.completed`, or
  `response.incomplete` when cut off), and its response must equal the whole answer, `cached_tokens` aside. That is
  stricter than before: a cut-off reply sent as `response.completed` used to fail nothing.
- **An A row passes as a 400** only if it is a listed template refusal (`TEMPLATE_REFUSALS`: A4's Llama message), with
  main's and the candidate's whole bodies equal. Any other non-200 fails, a 404/404 included.
- **A4b**, one call with a text-parts output, keeps that path at 200 on all three models.
- **B5** is the goal item with the `call_id` added, whole and streamed: main's answer must equal the candidate's, and
  both must equal the candidate's B1 and B3, `cached_tokens` aside. That is Fable's argument (main accepts the same
  item with any `call_id`, with an identical `GenReq`) run as a check.

Against a stub `axon serve` the script passes, and each of six planted bugs fails in its own rows:
- a cut-off reply sent as `response.completed`: Qwen3's B3;
- a stream's last response short one item: A5, B3 and B5 on each model;
- a 404 on everything: every row, W1 and Llama's A4 included;
- the candidate refusing the goal: B and W1;
- the candidate rendering the Llama A4 that main refuses: that A4;
- main's answer to the twin differing: B5.

The rerun is 1128-165829-41dd.

**Why `serve_gauges_settle_back_to_back` runs 5 more times.** At 23337f4, debug-assertion shard 1 (e344) failed this one
test, 429 passed and 1 failed, with `EOF in head` (`read_resp`, tests.rs:132), after 3 h 08 min on a loaded jade.
The release shard with the same filters (9da4) passed it, and so did #280's jade debug-assertion runs. The test keeps
one `/metrics` keep-alive connection open while it sends 200 one-token requests on other connections, and serve
closes a keep-alive connection that has been idle for `IDLE` (30 s, serve.rs:73). If one request took over 30 s on
the loaded host, the next `/metrics` read would get exactly this panic. That's a hypothesis: the panic doesn't say
which connection closed. The test sends `/v1/responses` requests too, but with a string `input`, which never reaches
the `function_call_output` branch this PR changes. All 5 runs on an idle jade passed, in 29–32 s each, so 200
requests average about 0.15 s. That fits a load flake. It doesn't prove the idle-close cause.

**At 23337f4** (43efbb3 with main 29fd8f8 merged in, #274's constrained tool calls among it; only CHANGELOG
conflicted, `responses.rs` exactly 43efbb3's):

| gate | result | job ID / log |
|---|---|---|
| build, clippy `-D warnings`, rustfmt | OK, clean | bella `~/.cache/axon-eval/logs/buildall-23337f4.log` |
| release suite, 3 shards (jade, CPU; `AXON_SKIP_FP8_MODEL_TESTS=1`) | **PASS**: 430, 288 and 220 passed, 0 failed | 1117-192015-9da4, -0ac3, -ca3a (group 7974) |
| debug-assertion suite, 3 shards (jade, CPU; `AXON_SKIP_FP8_MODEL_TESTS=1`) | 2809 and 6dc9 **PASS** (288 and 220 passed); e344 **FAILED**, 429 passed, 1 failed: `serve::tests::serve_gauges_settle_back_to_back` (above) | 1117-192016-e344, -2809, -6dc9 (group 7ba9) |
| mutants M1–M5, the candidate as control (`mutants.sh`, jade, CPU) | **PASS**: the candidate passed, each of M1–M5 failed its tests | 1117-192847-a771 |
| codex over the wire, the e2e (main 29fd8f8 vs 23337f4) | carried over to f8b69e3 (above); the e2e was never submitted | |

**Before the merges, at 43efbb3:**

| gate | result | job ID / log |
|---|---|---|
| build, clippy `-D warnings`, rustfmt | OK, clean | bella `~/.cache/axon-eval/logs/buildall-43efbb3.log` |
| targeted, debug-assertion build at c559c64: `serve::responses::`, `serve::tools::`, `serve::template_tests::`, `serve::api::` (jade, CPU) | 44 passed | 1117-093156-5057 |
| codex over the wire, before the version pin | PASS: request 2 carries `name` `goal_objective` and no `call_id`. Its codex was 0.169.0 (its log), and since 11-28 its capture is W1's request (above) | 1117-100614-67b4 |
| mutants M1–M5 | M1–M5 all killed; the job FAILED on its harness (below) | 1117-101610-fcdd |
| suites and the e2e | superseded by the merge, never finished (below) | |

43efbb3's suites never finished:
- 1117-100032-edd3 died when bella crashed.
- 1117-100032-14b5 and -1565 failed on jade, which has no FP8 checkpoint. Their `AXON_SKIP_FP8_MODEL_TESTS=1` reruns
  (`-r2`: 1117-135254-0612, -135255-8993, -135255-3c4f, -135256-c3d1, -135256-bf21, -135257-6768) were dropped when
  main moved; 0612 was killed 3 minutes into its run.
- Mutants fcdd killed every mutant but read the `--test-threads 1` that axon-run appends to a jade CPU job's argv as
  two more binaries. `mutants.sh` now stops at the first `-` argument; its rerun (1117-135947-69b2) was dropped too.

**Bit identity for requests main accepts.** These are exactly the requests where every `function_call_output` has a
`call_id` string. They take the first match arm, `Some(J::Str(id))`, which is main's `.and_then(J::str)`. They build
the same three keys in the same order, and nothing else in `items()` or `parse()` changed. Tests:
- `outputs_with_a_call_id_are_unchanged` pins that message. It runs six variants of the item: bare, with an `id`, with
  a `name`, with an empty name and a numeric id, with a numeric name and a null id, and with all of codex's fields.
  Each is tried alone and after a user message.
- `translates_to_chat` and `previous_response_id_continues` still pass unchanged.
- The serve md5 harnesses on bella (`serve_md5.py` from #166 and its `-share` versions) only drive `/v1/completions`
  and `/v1/chat/completions`, so they never reach this code. The e2e differential (`resp_e2e.py`, below) is the serve
  md5 for this path.

**The goal item.** `codex_goal_item_is_a_tool_message` takes the item byte for byte from the rollout of job
1114-192659-82f7 (axon-constrain arm, write-tests). It sends a codex-shaped request: a user message, `create_goal`'s
call, its output, then the goal item.
- The request parses to the same `ToolReq` as the chat request with a plain tool message (no `tool_call_id`) in that
  place. `tools::render` reads only the `ToolReq`, so every template renders the goal as that tool message, bit for bit.
- The stored history holds exactly `{"role": "tool", "content": goal}`. That holds for the item as sent, without its
  `id`, and with `"call_id": null` (the review round).
- Without its `name`, the item is a 400 with param `input`, and the message names both fields.
- `bad_shapes_are_400` gets five more shapes: codex's item without its name, a null `call_id` with a null `name`, an
  empty `name`, a numeric `name`, and a numeric `call_id` with a name.

**Codex over the wire** (`codex_wire.py` / `codex_wire.sh`; the review's SHOULD 3). The unit test's item comes from
codex's rollout, which is codex's own serialization, not the request body. So `codex exec` (0.169.0, bella's, the
version of the runs; any other version is WIRE FAIL) runs a write-tests prompt against a stub Responses server. The stub answers the first request
that offers `create_goal` with a call to it, and every later request with "Done.". The check passes if a saved
request carries a `function_call_output` with a non-empty `name` and no `call_id` (only codex can send one: the stub's
replies never hold one). That request is kept as it went over the wire (`goal-request.json`) and replayed in the e2e
(W1). No model, no GPU.

**e2e differential** (`resp_e2e.py` / `resp_e2e.sh`, in the eval scratch dir; sha256 in the PR body). It starts
`axon serve` from main (87be6fb since the second merge, 29fd8f8 after the first, 1a1d751 before) and from the candidate on CPU, one after the other, on Qwen2.5-0.5B (Qwen2.5 Hermes
tools; context 32768, for W1), Qwen3-0.6B (Qwen3) and Llama-3.2-1B (Llama 3.1 tools). Each gets the same greedy
requests, 40 tokens, each naming the model by the id the server reports on `/v1/models` (since 11-28, above):
- **A, requests main accepts.** Tools with no history; a call and its output; that output with codex's extra fields;
  two calls, one output given as text parts; the call and output streamed; instructions with no tools; a stored
  conversation continued by `previous_response_id`; one call with an output as text parts (A4b, since 11-28). Each
  must be 200 on both, and the candidate must equal main byte for byte, ids and timestamps dropped, every SSE event
  of a stream included. The one exception is a row the model's chat template refuses, and only Llama 3.1's "one call
  per assistant message" on A4 is listed: it must be the same 400 on both, the whole error body equal (since 11-28).
- **A7, an output with neither field.** 400 on both, with the same type, param and code. The message is this PR's to
  change, so the candidate's must name `'name'`.
- **B, the goal.** The goal item with its `id`, without it, and streamed. Main must answer 400 and the candidate 200.
  The candidate's answer must equal its answer to the chat-completions twin: same prompt tokens, reasoning, text and
  calls. The streamed one needs one terminal event, the one its status names (`response.incomplete` for a reply cut
  off by `max_output_tokens`), equal to the whole answer, `cached_tokens` aside (since 11-28).
- **B5, the main-accepted twin** (since 11-28). The goal item with a `call_id` added, whole and streamed: 200 on both,
  main's answer equal to the candidate's, and both equal to the candidate's answer to the goal, `cached_tokens` aside.
- **B4.** The goal stored (`store: true`), then continued by `previous_response_id`: 200 twice on the candidate.
- **C.** The goal item without its `name` is a 400 on both.
- **W1, codex's wire request** (from the wire check), on Qwen2.5-0.5B only. W1 sends `goal-request.json`'s bytes
  with three values spliced in. `stream` `true` becomes `false` in place, `model` becomes the server's id in place
  (since 11-28, above), and `"max_output_tokens":16,` goes after the opening brace. Every other byte is codex's, and
  the script asserts the result parses to the file's request with just those three fields changed. (Until shady's 9/10 round it re-serialized the parsed request: the same request, but not
  codex's bytes.) Main must answer 400, naming `call_id`, and the candidate 200.
- **W1 is required.** `resp_e2e.py` exits 2 without `--wire`, and its last line says whether W1 ran: `RESP-E2E PASS
  (0 failures, W1 OK)`, else FAIL with `W1 FAIL` or `W1 NOT RUN`. `resp_e2e.sh` refuses to start without the request,
  and `after_wire.sh` submits the e2e only after a WIRE PASS, with an `--expect` that needs `W1 OK`. Before, a failed
  wire check meant an e2e without W1 that could still read PASS.

**Mutants** (sources at bella `~/.cache/axon-eval/mut/M*.rs`, each a copy of 43efbb3's `responses.rs` with one hunk
changed, overlaid on the merged tree, whose `responses.rs` is 43efbb3's; release test builds, `serve::responses::`):

| mutant | the one change | must fail |
|---|---|---|
| M1-main | main's arm back (`call_id` required) | `codex_goal_item_is_a_tool_message` |
| M2-no-name-needed | `(None \| Some(J::Null), _) => None` | `bad_shapes_are_400`, `codex_goal_item_is_a_tool_message` |
| M3-any-call-id | `(_, Some(J::Str(n))) if !n.is_empty() => None` | `bad_shapes_are_400` |
| M4-name-first | that arm before the `call_id` arm | `outputs_with_a_call_id_are_unchanged` |
| M5-no-null-call-id | `(None, Some(J::Str(n))) ...` (no `\| Some(J::Null)`) | `codex_goal_item_is_a_tool_message` |

M5 replaces 7a6c175's M5, which undid the item-`id` fallback the review round removed.

## Review
shady 8/10 SHIP-AFTER-FIXES on 16a5d7a ([comment 6951583424](https://github.com/HaseebKhalid1507/Axon/pull/278#issuecomment-6951583424)):
- **MUST, fixed in the script.** The e2e's A7 compared the whole 400 body, message included, and this PR changes that
  message. 1117-093917-0144 would have failed on every model. It was killed while still queued.
- **SHOULD 1, fixed.** A1–A6 must be 200, not just equal.
- **SHOULD 2, fixed.** A null `call_id` with a name is now tested; it kills the mutant without `| Some(J::Null)` (M5).
- **SHOULD 3, done.** Codex over the wire, above.
- **NITs.** No `tool_call_id` (above); the stored-goal continuation (B4); the mutants published (above).

shady 9/10 SHIP on 2349d37 ([comment 6952843291](https://github.com/HaseebKhalid1507/Axon/pull/278#issuecomment-6952843291)),
scripts and docs only, the code still 43efbb3 (its queued suites and mutants kept):
- **SHOULD, fixed.** The e2e gate needs W1 (above). 1117-103536-0b4d, submitted with W1 but by the old scripts, was
  dropped while queued.
- **NITs.** W1 sends codex's bytes (above). `codex_wire.py` pins codex 0.169.0, so the wire check runs again (ed9d;
  dropped on 11-28 for 67b4's capture, above), and its docstring says it scans every request. CHANGELOG entry.

shady 9/10 SHIP on 9af6df6 ([comment 6965259162](https://github.com/HaseebKhalid1507/Axon/pull/278#issuecomment-6965259162))
and on 4fe1e11 ([comment 6974658954](https://github.com/HaseebKhalid1507/Axon/pull/278#issuecomment-6974658954)),
verify-only passes on the two merges of main. SHOULD (a follow-up): on `EOF in head`, `serve_gauges_settle_back_to_back`
should say how long its `/metrics` connection sat idle, so the next failure tells a load flake from a server bug.

Fable 9/10 SHIP, second-family, on 4fe1e11 ([comment 7245752949](https://github.com/HaseebKhalid1507/Axon/pull/278#issuecomment-7245752949)).
No MUST.
- **Ruling: the W1 e2e isn't needed before merge.** Fable traced 67b4's captured request through `parse()`: its seven
  items land in main's arms except the last, the goal, which lands in the new arm. Every body the PR newly accepts
  gives a `GenReq` that main already builds for the same item with a `call_id`. W1 is confirmation, not a gate, and
  it isn't blocked by bella either: the e2e runs on jade. So it was run anyway, from 67b4's capture (above).
- **SHOULD 1 and 2, in #281** (tests only): a unit fixture of the capture's request shape, and a unit test of a
  stored goal continued by `previous_response_id`.
- **SHOULD 3, fixed here.** This log's and the PR body's rows still said PENDING for 671c and 4905, which had passed.

## Results
At f8b69e3 the targeted regate passed (671c and 4905, 226 passed and 0 failed in each build), and so did the 5 runs
(a7c5). The e2e with W1 from 67b4's capture is 1128-165829-41dd (gatewatch `eval-f8b69e3-e2e-r3`), submitted on
11-28 after its first two runs (bf33, 9264) failed on the harness. The lead merges only after it passes. At 23337f4 every gate that ran passed except one debug-assertion
test, which the 5 runs were for. Not a performance change: no pp/tg numbers apply.

## What didn't work / not done
- Harmony (gpt-oss) still refuses a tool message with no assistant call before it, from either API. llama.cpp's
  template does the same. codex's goal always follows a call (above), so this doesn't come up. If it ever did, the
  item's `name` could stand in for the call's name in Harmony, but that is a template change and outside this fix.
- llama-server keeps refusing the item. Under codex, Axon now gets further than llama.cpp does.
