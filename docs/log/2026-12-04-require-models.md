# 2026-12-04: AXON_REQUIRE_MODELS: a missing test model fails instead of skipping

## What changed
- `testutil::require_model(path)`: when `AXON_REQUIRE_MODELS` is set (not empty, not `0`) and `path` is missing, it
  panics with `<path> is missing and AXON_REQUIRE_MODELS is set: ...`. Otherwise it does nothing, and the caller
  skips as before.
- Every test that skips on a missing model file now calls it just before the skip:
  - testutil: `model_path`, `qwen3_model`, `llama_model_path` (there it also beats `AXON_SKIP_MODEL_TESTS`),
    `mistral_model`, `gemma3_model_path`, `moe_model_path`, `ds2_model` (still opt-in through `AXON_TEST_DS2`) and
    `gptoss_model_path`;
  - the tests' own loaders: `hybrid::tests::mapped`, `cuda::qwen2::tests::model_at`, `cuda::qwen2::pipeline::tests::mapped`,
    `cuda::qwen2::yarn_eval::model`, `draft`'s `load`, the two `cuda::tests` dequant tests,
    `numerics::graded_catches_another_model` and `deepseek2_tests::kimi_tokenizer_matches_hf`.
- `fp8_model_path`: with `AXON_REQUIRE_MODELS` set, `AXON_SKIP_FP8_MODEL_TESTS` / `AXON_SKIP_MODEL_TESTS` no longer
  turn a missing FP8 checkpoint into a skip. It fails as it does on a host without the skip variables.
- Not covered: `safetensors_tests::opt` (hf/Qwen2.5-0.5B-Instruct, hf/Qwen3-0.6B-meta, hf/Llama-3.2-1B-Instruct[-meta]).
  Those directories exist only on bella, and no pod can fetch them, because devstack's models.tsv has no rows for
  them. Requiring them would fail every pod run of the suite. The doc comment on `opt` says this.
- New unit tests in testutil: `require_models_values`, `require_model_panics_when_models_are_required` and
  `require_model_lets_the_skip_through_otherwise`.

## Why
When a model file was missing, a test printed `skipping: <file> not present` and returned. libtest reports a test
that returns early as `ok`. A pod booked without the right files therefore passed gates without testing anything.
joestar's first #292 (moetune) regate jobs did exactly that on the MoE models: `moe_model_path` is "optional".
devstack (axon-remote) now sets `AXON_REQUIRE_MODELS=1` on every pod and remote-node run, unless the job sets
`AXON_SKIP_MODEL_TESTS` or `AXON_REQUIRE_MODELS` itself. axon-run won't place a test binary on a pod unless the job's
model files are known (learned or `--models`) and that pod has all of them. A REQUIRE panic on a gate pod is
treated as an infra failure, so the job is requeued instead of counted as a gate FAIL. bella runs don't set the
variable, and bella has every model these tests name.

## Verified
- clippy (lib, tests, bin; `-D warnings`) and rustfmt clean. Release + dbg test harnesses were built on bella
  (nice 19, cores 22-23).
- The three testutil unit tests pass in the release harness.
- Live run on bella's CPU (`CUDA_VISIBLE_DEVICES=`), `serve::tests::serve_cpu_matches_gen` with
  `AXON_TEST_MODEL=/nonexistent/x.gguf AXON_SKIP_MODEL_TESTS=1`:
  - without `AXON_REQUIRE_MODELS`: `skipping: ... not present and AXON_SKIP_MODEL_TESTS is set`, then `ok` (the
    hollow pass).
  - with `AXON_REQUIRE_MODELS=1`: `panicked at src/testutil.rs:139:9: /nonexistent/x.gguf is missing and
    AXON_REQUIRE_MODELS is set ...`, then `FAILED`.
- Gates on pods (`--on pods`; bella is held): fast + full tiers. Their job ids are in the PR body.
