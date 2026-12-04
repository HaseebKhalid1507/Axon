//! Helpers shared by the unit tests.

use crate::gguf::{self, Model};
use std::path::{Path, PathBuf};

pub const MODEL: &str = "models/qwen2.5-0.5b-q4_k_m.gguf";
/// The qwen3 test model (`AXON_TEST_QWEN3` overrides it).
pub const QWEN3_MODEL: &str = "models/Qwen3-0.6B-Q8_0.gguf";
/// The llama test model (`AXON_TEST_LLAMA` overrides it): head_dim 64,
/// 4 query heads per kv head, tied output, Llama 3 RoPE factors.
pub const LLAMA_MODEL: &str = "models/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
/// The optional SentencePiece test model (`AXON_TEST_MISTRAL` overrides it).
pub const MISTRAL_MODEL: &str = "models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf";
pub const GEMMA3_MODEL: &str = "models/google_gemma-3-1b-it-Q8_0.gguf";
/// The 1.5B Qwen2.5 test model (`AXON_TEST_TARGET` overrides it): the draft
/// tests' target and the draft server's main model.
pub const TARGET_MODEL: &str = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf";

/// Whether the GPU's prompt planner (`Lm::prompt_chunks`) cut n tokens
/// differently from the old fixed cut (`chunk_ranges(n, prefill_batch)`).
/// The planner's wave split depends on the SM count, so for some lengths
/// it picks prefill_batch + the rest on one GPU and not on another (the
/// 1532-token chat turn on an RTX 4090, 128 SMs, job 1027-021156-1252).
/// When the cuts are equal, a NOTE on stderr says a test's planner-vs-old
/// check proves nothing on this GPU, instead of a host-dependent failure.
pub fn planner_cut_differs(
    plan: &[std::ops::Range<usize>],
    old: &[std::ops::Range<usize>],
    sms: u32,
    what: &str,
) -> bool {
    let differs = plan != old;
    if !differs {
        eprintln!(
            "NOTE: {what}: planner cut == prefill_batch cut on this GPU ({sms} SMs), {plan:?}; \
             the planner-vs-old check is vacuous here"
        );
    }
    differs
}

/// Reference data made by `scripts/oracle/make_fixtures.py`, committed to the repo.
pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The FP8 test checkpoint: RedHatAI/Qwen2.5-0.5B-Instruct-FP8-dynamic, a
/// Hugging Face directory (`AXON_TEST_FP8_MODEL` overrides it).
pub const FP8_MODEL: &str = "models/hf/Qwen2.5-0.5B-Instruct-FP8-dynamic";

/// The variables that let a missing `FP8_MODEL` skip its tests:
/// `AXON_SKIP_MODEL_TESTS` (every model test, CI) and
/// `AXON_SKIP_FP8_MODEL_TESTS` (only this checkpoint's, for a host with the
/// GGUFs but not it).
const FP8_SKIP_VARS: [&str; 2] = ["AXON_SKIP_MODEL_TESTS", "AXON_SKIP_FP8_MODEL_TESTS"];

/// Path of the FP8 checkpoint (`FP8_MODEL`), or None to skip.
///
/// A missing checkpoint is a test failure, as a missing GGUF is
/// (`model_path`), unless one of `FP8_SKIP_VARS` is set. It used to skip
/// quietly, and libtest reports a test that returns early as `ok`, so gate
/// runs on GPUs without the checkpoint showed the FP8 gate passing when it
/// had never run (#193). The callers check for a usable GPU first
/// (`gpu_fp8_fast_vs_exact_sanity` for an sm_89+ one; the exact-mode test runs
/// on any), so a host without one, CI included, never gets here.
pub fn fp8_model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_FP8_MODEL") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(FP8_MODEL),
    };
    // With AXON_REQUIRE_MODELS a missing checkpoint fails here, naming the
    // setting, whatever skip variable is set (not with the advice below to
    // set one: #295's review).
    require_model(&path.join("model.safetensors"));
    let skip = FP8_SKIP_VARS
        .into_iter()
        .find(|v| std::env::var_os(v).is_some());
    match fp8_checkpoint_or_skip(path, skip) {
        Fp8Checkpoint::Use(p) => Some(p),
        Fp8Checkpoint::Skip(why) => {
            skip_note(format_args!("{why}"));
            None
        }
    }
}

/// `fp8_checkpoint_or_skip`'s decision.
#[derive(Debug, PartialEq)]
enum Fp8Checkpoint {
    /// The checkpoint is there.
    Use(PathBuf),
    /// It isn't and a skip variable is set: the test skips, saying this.
    Skip(String),
}

/// `fp8_model_path`'s rule, given the skip variable that is set, if any:
/// use `path` if it holds a model.safetensors, else skip (why) with a skip
/// variable, else a panic. It decides and says nothing: the caller, the
/// test that skips, prints the skip (`skip_note`), so this rule's own unit
/// tests print no skip line into a suite's log (#197's review: they did,
/// and axon-run read the run as one whose test had skipped itself).
fn fp8_checkpoint_or_skip(path: PathBuf, skip: Option<&str>) -> Fp8Checkpoint {
    if path.join("model.safetensors").exists() {
        return Fp8Checkpoint::Use(path);
    }
    if let Some(var) = skip {
        return Fp8Checkpoint::Skip(format!(
            "the FP8 checkpoint {} is not present and {var} is set",
            path.display()
        ));
    }
    panic!(
        "the FP8 checkpoint {} is missing (no model.safetensors). Download \
         RedHatAI/Qwen2.5-0.5B-Instruct-FP8-dynamic into it (see CONTRIBUTING.md), or set \
         AXON_SKIP_FP8_MODEL_TESTS=1 to skip the tests that need it.",
        path.display()
    );
}

/// `AXON_REQUIRE_MODELS` (set, not empty, not `0`): every test model file is
/// required. devstack sets it on pod and remote-node runs: a test whose model
/// wasn't on the host printed `skipping: ... not present` and passed, so a pod
/// without the right files passed gates that had tested nothing (#292's first
/// regate jobs, 12-03). With it set, `require_model` panics where such a test
/// would skip, and it beats `AXON_SKIP_MODEL_TESTS` / `AXON_SKIP_FP8_MODEL_TESTS`.
pub fn require_models() -> bool {
    models_required(std::env::var_os("AXON_REQUIRE_MODELS").as_deref())
}

/// `require_models`' rule for a value of the variable.
fn models_required(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_some_and(|v| !v.is_empty() && v != "0")
}

/// A test is about to skip because the model file (or checkpoint) at `path`
/// isn't there: with `AXON_REQUIRE_MODELS` set (`require_models`), panic
/// instead, naming it. Call it right before the skip.
pub fn require_model(path: &Path) {
    require_model_if(path, require_models());
}

/// `require_model`'s rule, given whether models are required.
fn require_model_if(path: &Path, required: bool) {
    if required && !path.exists() {
        panic!(
            "{} is missing and AXON_REQUIRE_MODELS is set: this host lacks a model the test \
             needs (a skip here would pass without testing anything)",
            path.display()
        );
    }
}

#[test]
fn require_models_values() {
    assert!(!models_required(None));
    assert!(!models_required(Some("".as_ref())));
    assert!(!models_required(Some("0".as_ref())));
    assert!(models_required(Some("1".as_ref())));
    assert!(models_required(Some("yes".as_ref())));
}

#[test]
#[should_panic(expected = "no-model-here.gguf is missing and AXON_REQUIRE_MODELS is set")]
fn require_model_panics_when_models_are_required() {
    require_model_if(&fixtures().join("no-model-here.gguf"), true);
}

#[test]
fn require_model_lets_the_skip_through_otherwise() {
    // Not required: the caller skips as before.
    require_model_if(&fixtures().join("no-model-here.gguf"), false);
    // Required and there: nothing to say.
    require_model_if(&fixtures(), true);
}

/// How a test takes its model file being missing (`present`).
#[derive(Clone, Copy)]
pub enum IfMissing<'a> {
    /// An optional model: skip, saying `skipping: <path> not present<note>`.
    Skip(&'a str),
    /// A failure, `<path> is missing. <how to get it>, or set
    /// AXON_SKIP_MODEL_TESTS=1 ...`, unless `AXON_SKIP_MODEL_TESTS` is set
    /// (CI): then skip.
    Fail(&'a str),
}

/// Is the model file at `path` there? If not, the test skips (false, said
/// on stderr) or fails, as `if_missing` says; with `AXON_REQUIRE_MODELS` set
/// it always fails (`require_model`). Every test that skips on a missing
/// model file asks here, so none can skip past the setting (#295's review:
/// `require_model` placed by hand at 17 skips, and the draft server's skip
/// had none). `require_models_wired` checks that each getter here asks.
pub fn present(path: &Path, if_missing: IfMissing) -> bool {
    let skip_all = std::env::var_os("AXON_SKIP_MODEL_TESTS").is_some();
    match present_or(path, if_missing, require_models(), skip_all) {
        Ok(()) => true,
        Err(why) => {
            eprintln!("skipping: {why}");
            false
        }
    }
}

/// `present`'s rule, given whether models are required and whether
/// `AXON_SKIP_MODEL_TESTS` is set: Ok if `path` is there, Err(why) to skip,
/// else a panic. It says nothing (the caller prints the skip), so its own
/// tests print no skip line into a suite's log (as `fp8_checkpoint_or_skip`).
fn present_or(
    path: &Path,
    if_missing: IfMissing,
    required: bool,
    skip_all: bool,
) -> Result<(), String> {
    if path.exists() {
        return Ok(());
    }
    require_model_if(path, required);
    match if_missing {
        IfMissing::Skip(note) => Err(format!("{} not present{note}", path.display())),
        IfMissing::Fail(_) if skip_all => Err(format!(
            "{} not present and AXON_SKIP_MODEL_TESTS is set",
            path.display()
        )),
        IfMissing::Fail(how) => panic!(
            "{} is missing. {how}, or set AXON_SKIP_MODEL_TESTS=1 to skip the tests that need it.",
            path.display()
        ),
    }
}

#[test]
fn present_rule() {
    let here = fixtures().join("tokens_kimi.json");
    let gone = fixtures().join("no-model-here.gguf");
    for (req, all) in [(false, false), (false, true), (true, false), (true, true)] {
        for how in [IfMissing::Skip(" (optional)"), IfMissing::Fail("Get it")] {
            assert_eq!(present_or(&here, how, req, all), Ok(()));
        }
    }
    let skip = |how, all| present_or(&gone, how, false, all).unwrap_err();
    assert_eq!(
        skip(IfMissing::Skip(" (optional)"), false),
        format!("{} not present (optional)", gone.display())
    );
    assert_eq!(
        skip(IfMissing::Skip(""), true),
        format!("{} not present", gone.display())
    );
    assert_eq!(
        skip(IfMissing::Fail("Get it"), true),
        format!(
            "{} not present and AXON_SKIP_MODEL_TESTS is set",
            gone.display()
        )
    );
}

#[test]
#[should_panic(expected = "no-model-here.gguf is missing. Get it, or set AXON_SKIP_MODEL_TESTS=1")]
fn present_fails_a_required_model_without_the_skip_variable() {
    let _ = present_or(
        &fixtures().join("no-model-here.gguf"),
        IfMissing::Fail("Get it"),
        false,
        false,
    );
}

#[test]
#[should_panic(expected = "no-model-here.gguf is missing and AXON_REQUIRE_MODELS is set")]
fn present_fails_an_optional_model_when_models_are_required() {
    let _ = present_or(
        &fixtures().join("no-model-here.gguf"),
        IfMissing::Skip(""),
        true,
        false,
    );
}

#[test]
#[should_panic(expected = "no-model-here.gguf is missing and AXON_REQUIRE_MODELS is set")]
fn present_requirement_beats_the_skip_variable() {
    let _ = present_or(
        &fixtures().join("no-model-here.gguf"),
        IfMissing::Fail("Get it"),
        true,
        true,
    );
}

/// Each model getter here, by name, with the variable that overrides its
/// path: what `require_models_wired` runs in a child.
const GETTERS: [(&str, &str); 11] = [
    ("model_path", "AXON_TEST_MODEL"),
    ("qwen3_model", "AXON_TEST_QWEN3"),
    ("llama_model_path", "AXON_TEST_LLAMA"),
    ("mistral_model", "AXON_TEST_MISTRAL"),
    ("gemma3_model_path", "AXON_TEST_GEMMA3"),
    ("moe_model_path", "AXON_TEST_MOE"),
    ("moe_model_path_small", "AXON_TEST_MOE_SMALL"),
    ("gptoss_model_path", "AXON_TEST_GPTOSS"),
    ("ds2_model", "AXON_TEST_DS2"),
    ("fp8_model_path", "AXON_TEST_FP8_MODEL"),
    ("target_model_path", "AXON_TEST_TARGET"),
];

/// `require_models_wired`'s child: calls the getter named by
/// `AXON_REQUIRE_GETTER` (nothing without it, as under `--include-ignored`).
#[test]
#[ignore = "a child of require_models_wired"]
fn require_models_child() {
    let Some(g) = std::env::var_os("AXON_REQUIRE_GETTER") else {
        return;
    };
    let got = match g.to_str().unwrap_or("?") {
        "model_path" => model_path().is_some(),
        "qwen3_model" => qwen3_model().is_some(),
        "llama_model_path" => llama_model_path().is_some(),
        "mistral_model" => mistral_model().is_some(),
        "gemma3_model_path" => gemma3_model_path().is_some(),
        "moe_model_path" => moe_model_path(false).is_some(),
        "moe_model_path_small" => moe_model_path(true).is_some(),
        "gptoss_model_path" => gptoss_model_path().is_some(),
        "ds2_model" => ds2_model().is_some(),
        "fp8_model_path" => fp8_model_path().is_some(),
        "target_model_path" => target_model_path().is_some(),
        other => panic!("no getter {other}"),
    };
    println!("CHILD RETURNED {got}");
}

/// Every model getter here asks `require_model` (#295's review: delete the
/// call from `moe_model_path` and the rule's own tests still passed). Each
/// runs in a child of this test binary with `AXON_REQUIRE_MODELS=1`,
/// `AXON_SKIP_MODEL_TESTS=1` and its path pointed at a file that isn't
/// there, under tests/fixtures/ (never models/, so this test's output can't
/// read as a host lacking a model to devstack); the child must fail with
/// the setting's panic. A getter that skips instead returns, and the child
/// passes.
#[test]
fn require_models_wired() {
    let gone = fixtures().join("no-model-here.gguf");
    let mut bad = Vec::new();
    for (getter, var) in GETTERS {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--ignored", "--test-threads", "1"])
            .arg("testutil::require_models_child")
            .env("AXON_REQUIRE_GETTER", getter)
            .env("AXON_REQUIRE_MODELS", "1")
            .env("AXON_SKIP_MODEL_TESTS", "1")
            .env("AXON_SKIP_FP8_MODEL_TESTS", "1")
            .env(var, &gone)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).to_string()
            + &String::from_utf8_lossy(&out.stderr);
        let want = "no-model-here.gguf is missing and AXON_REQUIRE_MODELS is set";
        let want_fp8 =
            "no-model-here.gguf/model.safetensors is missing and AXON_REQUIRE_MODELS is set";
        let ok = !out.status.success()
            && text.contains("test result: FAILED. 0 passed; 1 failed")
            && text.contains(if getter == "fp8_model_path" {
                want_fp8
            } else {
                want
            });
        if !ok {
            bad.push(format!("{getter} ({var}):\n{text}"));
        }
    }
    assert!(
        bad.is_empty(),
        "getters that don't fail a missing model under AXON_REQUIRE_MODELS:\n{}",
        bad.join("\n")
    );
}

/// Say on stderr that the running test skips, and why:
/// `skipping: {why} ({test})`. Straight to stderr, as `serialize_gpu` does:
/// libtest captures eprintln! inside a test and shows it only if the test
/// fails, so a skip said with eprintln! reads as a bare `... ok` in a gate
/// log, as #193's skips did. The test's name is its thread's (libtest names
/// each test's thread), since parallel tests' lines interleave; one write,
/// so the line stays whole.
pub fn skip_note(why: std::fmt::Arguments) {
    note_line("skipping", why);
}

/// Say on stderr, as `skip_note` does, that the running test didn't run its
/// checks because an opt-in variable is unset: `not run: {why} ({test})`.
/// Not a skip line (devstack reads `skipping` as a test that skipped itself);
/// it makes the opt-in visible in a gate log, where the test reads `ok`.
pub fn not_run_note(why: std::fmt::Arguments) {
    note_line("not run", why);
}

fn note_line(what: &str, why: std::fmt::Arguments) {
    use std::io::Write;
    let line = format!(
        "{what}: {why} ({})\n",
        std::thread::current().name().unwrap_or("?")
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
}

#[test]
fn fp8_checkpoint_present_is_used() {
    let dir = std::env::temp_dir().join(format!("axon-fp8-ckpt-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), b"").unwrap();
    let got = fp8_checkpoint_or_skip(dir.clone(), None);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(got, Fp8Checkpoint::Use(dir));
}

#[test]
fn fp8_checkpoint_missing_skips_only_when_asked() {
    let missing = fixtures().join("no-fp8-checkpoint-here");
    for var in FP8_SKIP_VARS {
        // The reason names the path and the variable that was set.
        let why = format!(
            "the FP8 checkpoint {} is not present and {var} is set",
            missing.display()
        );
        assert_eq!(
            fp8_checkpoint_or_skip(missing.clone(), Some(var)),
            Fp8Checkpoint::Skip(why)
        );
    }
}

#[test]
#[should_panic(expected = "no-fp8-checkpoint-here is missing (no model.safetensors). Download")]
fn fp8_checkpoint_missing_fails() {
    fp8_checkpoint_or_skip(fixtures().join("no-fp8-checkpoint-here"), None);
}

/// Path of the test model (`AXON_TEST_MODEL` overrides MODEL; fixture-based
/// tests like matches_ollama only make sense for MODEL), or None to skip.
///
/// A missing model is a test failure, not a silent pass. CI doesn't have the
/// 470 MB file, so it opts out explicitly with `AXON_SKIP_MODEL_TESTS=1`.
pub fn model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_MODEL") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(MODEL),
    };
    present(&path, IfMissing::Fail("Download it (see CONTRIBUTING.md)")).then_some(path)
}

/// The real model, for tests that need it.
pub fn model() -> Option<Model> {
    model_with(None)
}

/// `model`, copied into anonymous memory (Some(true)) or file-mapped
/// (Some(false)); None loads it as `axon` does for the CPU (`gguf::load`:
/// mapped, the product's policy for a model that repacks).
pub fn model_with(copy: Option<bool>) -> Option<Model> {
    let path = model_path()?;
    let path = path.to_str().expect("utf-8 path");
    Some(
        match copy {
            None => gguf::load(path),
            Some(_) => gguf::load_with(path, copy),
        }
        .expect("load model"),
    )
}

/// The qwen3 test model, or None to skip (`AXON_SKIP_MODEL_TESTS`, as
/// `model_path`).
pub fn qwen3_model() -> Option<Model> {
    let path = match std::env::var_os("AXON_TEST_QWEN3") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(QWEN3_MODEL),
    };
    if !present(
        &path,
        IfMissing::Fail("Download Qwen3-0.6B-Q8_0.gguf (Qwen/Qwen3-0.6B-GGUF)"),
    ) {
        return None;
    }
    Some(gguf::load(path.to_str().expect("utf-8 path")).expect("load qwen3 model"))
}

/// The llama test model, or None to skip (`AXON_SKIP_MODEL_TESTS`, as
/// `model_path`).
pub fn llama_model() -> Option<Model> {
    let path = llama_model_path()?;
    Some(gguf::load(path.to_str().expect("utf-8 path")).expect("load llama model"))
}

/// Path of the llama test model, or None to skip (`AXON_SKIP_MODEL_TESTS`,
/// as `model_path`).
pub fn llama_model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_LLAMA") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(LLAMA_MODEL),
    };
    let how = "Download Llama-3.2-1B-Instruct-Q4_K_M.gguf (bartowski/Llama-3.2-1B-Instruct-GGUF)";
    present(&path, IfMissing::Fail(how)).then_some(path)
}

/// `TARGET_MODEL`'s path (`AXON_TEST_TARGET` overrides it), or None to skip
/// (`AXON_SKIP_MODEL_TESTS`, as `model_path`).
pub fn target_model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_TARGET") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(TARGET_MODEL),
    };
    let how = "Download qwen2.5-1.5b-instruct-q4_k_m.gguf (Qwen/Qwen2.5-1.5B-Instruct-GGUF)";
    present(&path, IfMissing::Fail(how)).then_some(path)
}

/// The Mistral test model (`AXON_TEST_MISTRAL` overrides the path):
/// Mistral-7B-Instruct-v0.3 Q4_K_M, a SentencePiece vocabulary with
/// `[INST]` control tokens. Optional (4.4 GB): None, with a note, when it's
/// missing.
pub fn mistral_model() -> Option<Model> {
    let path = match std::env::var_os("AXON_TEST_MISTRAL") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(MISTRAL_MODEL),
    };
    if !present(
        &path,
        IfMissing::Skip(" (bartowski/Mistral-7B-Instruct-v0.3-GGUF, optional)"),
    ) {
        return None;
    }
    Some(gguf::load(path.to_str().expect("utf-8 path")).expect("load mistral model"))
}

/// Path of the Gemma 3 test model (`AXON_TEST_GEMMA3` overrides it):
/// bartowski's google_gemma-3-1b-it Q8_0. Optional (1.1 GB): None, with a
/// note, when it's missing.
pub fn gemma3_model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_GEMMA3") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(GEMMA3_MODEL),
    };
    present(
        &path,
        IfMissing::Skip(" (bartowski/google_gemma-3-1b-it-GGUF, optional)"),
    )
    .then_some(path)
}

/// The Gemma 3 test model (`gemma3_model_path`), or None to skip.
pub fn gemma3_model() -> Option<Model> {
    let path = gemma3_model_path()?;
    Some(gguf::load(path.to_str().expect("utf-8 path")).expect("load gemma3 model"))
}

/// The qwen3moe test models (`AXON_TEST_MOE` / `AXON_TEST_MOE_SMALL`
/// override them). MOE_MODEL: mradermacher's Qwen3-30B-A3B-Instruct-Pruned-2B
/// Q4_K_M, 3 layers with the 30B's exact shapes and type mix (128 experts,
/// top-8, Q6_K down in layer 2); gibberish out, every kernel exercised.
/// MOE_SMALL_MODEL: Qwen3-MOE-4x0.6B Q4_K_M (4 experts, top-2, 28 layers),
/// coherent text. Optional (1.5 / 1.0 GB): None, with a note, when missing.
pub const MOE_MODEL: &str = "models/Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf";
pub const MOE_SMALL_MODEL: &str = "models/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-V1.2.Q4_K_M.gguf";

/// `MOE_MODEL` (small: `MOE_SMALL_MODEL`)'s path, or None to skip.
pub fn moe_model_path(small: bool) -> Option<PathBuf> {
    let (var, rel) = match small {
        false => ("AXON_TEST_MOE", MOE_MODEL),
        true => ("AXON_TEST_MOE_SMALL", MOE_SMALL_MODEL),
    };
    let path = match std::env::var_os(var) {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(rel),
    };
    present(&path, IfMissing::Skip(" (optional)")).then_some(path)
}

/// The qwen3moe test model (`moe_model_path`), or None to skip.
pub fn moe_model(small: bool) -> Option<Model> {
    let path = moe_model_path(small)?;
    Some(load_moe(&path).expect("load moe model"))
}

/// deepseek2's real-model test file: Moonlight-16B-A3B-Instruct Q4_K_M
/// (10.54 GB; the CPU model repacks it into ~10.5 GB of RAM more).
pub const DS2_MODEL: &str = "models/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf";

/// `DS2_MODEL` if AXON_TEST_DS2 names it (1: the default path), else None:
/// opt-in, so a suite never loads it by accident (bella's memory rule:
/// > 8 GB of RAM runs on a pod).
///
/// Unset (or empty, `0`), the test says so (`not_run_note`): it reads `ok`
/// in a gate log without having run (#295's review).
pub fn ds2_model() -> Option<Model> {
    let v = std::env::var("AXON_TEST_DS2").unwrap_or_default();
    let path = match v.as_str() {
        "" | "0" => {
            not_run_note(format_args!(
                "AXON_TEST_DS2 unset (opt-in: 1, or a path, runs the {DS2_MODEL} checks)"
            ));
            return None;
        }
        "1" => Path::new(env!("CARGO_MANIFEST_DIR")).join(DS2_MODEL),
        p => PathBuf::from(p),
    };
    if !present(&path, IfMissing::Skip(" (optional)")) {
        return None;
    }
    // The default loader: mapped (a MoE model is `MapOnly`, as `load_moe`)
    // and under the strict release guard (`Model::strict_release`), so a
    // read of a released tensor (residency releases what it uploaded) fails
    // here as it would on a copy.
    let m = gguf::load(path.to_str().expect("utf-8 path")).expect("load deepseek2 model");
    assert!(m.file_backed(), "a MoE model is mapped");
    Some(m)
}

/// A MoE test model loaded as `axon` runs one: the file mapped, never
/// copied (`load_to_run`'s `CopyWish::MapOnly` for MoE models; `gguf::load`
/// does the same now). The copy path (`gguf::load_with(_, None)`) copies a
/// file under 60% of `MemAvailable` into anonymous memory, and then
/// `moe::check_ram`, which counts the r8 arena against `MemAvailable`, sees
/// the copy as used RAM: Moonlight (10.5 GB) copied on a host with 18 GB
/// available leaves ~10 GB and the 11.3 GB check refuses, while the same
/// host with less free memory maps the file and passes. Forced mapped here
/// whatever AXON_MMAP says, as `MapOnly` is.
pub fn load_moe(path: &Path) -> std::io::Result<Model> {
    gguf::load_with(path.to_str().expect("utf-8 path"), Some(false))
}

pub fn read_json(rel: &str) -> serde_json::Value {
    let path = fixtures().join(rel);
    let s = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The GPU, for tests that need one, or None to skip.
///
/// Like `model_path`: no usable GPU (no driver, no device, or it won't
/// open) is a test failure, not a silent pass. Machines without one (CI)
/// opt out explicitly with `AXON_SKIP_GPU_TESTS=1`.
///
/// GPU tests run one at a time: the calling test holds a process-wide lock
/// until its thread ends (libtest runs each test on its own thread). Two
/// reasons. On cards under 16 GiB (a 6 GB laptop 4050, a 12 GB 5070 Ti)
/// tests that load models at once run out of VRAM. And on 24 GiB RTX 4090
/// pods, GPU tests in flight together in one process were observed to lose
/// the whole context to CUDA_ERROR_ILLEGAL_ADDRESS, every later GPU test
/// with it. That was seen on EPYC hosts with the AMD IOMMU on, while
/// processes were being started on the host. Never with one GPU test at a
/// time. The cause is a hypothesis (driver or host, not shown to be
/// Axon's): docs/log/2026-10-18-cuda-concurrency.md.
///
/// `AXON_TEST_GPU_SERIAL=0` turns the lock off (hunting:
/// cuda::qwen2::tests::gpu_concurrency_matrix_hunt). Any other value, or
/// none, leaves it on.
///
/// A thread that a GPU test spawns must not call `gpu()` while its parent
/// holds the lock: it would wait forever. Instead of hanging the suite,
/// such a wait panics once one holder has kept the lock for
/// `AXON_TEST_GPU_LOCK_TIMEOUT` seconds (default 2700, 45 min). No GPU test
/// was known to come near that until the FP8 graded gate: it computed its
/// CPU reference while holding the lock, and on packed pods held it for
/// over 2700 s (#232). A test with CPU work of its own does it before it
/// calls `gpu` (`gpu_cc` says beforehand whether its GPU half will run).
/// The slowest other GPU test measured is ~4 min on a packed pod
/// (prefill_batchings_q8_1_5b, 235 s with 4 threads contending); a debug
/// build on a laptop GPU can take a few times longer. The clock runs per
/// holder, so waiting through a queue of other tests doesn't count.
pub fn gpu() -> Option<crate::cuda::Gpu> {
    let g = open_gpu()?;
    serialize_gpu(&g);
    Some(g)
}

/// GPU 0's compute capability, read without the GPU test lock (opening
/// the device is what `gpu` does before it waits for the lock). For a test
/// that runs its CPU half first and needs to know beforehand whether its
/// GPU half can run at all (#232: `cuda::qwen2::tests::fp8`'s graded
/// gate). Its GPU work still goes through `gpu`. None: skipped, as `gpu`
/// skips (no usable GPU, AXON_SKIP_GPU_TESTS set).
pub fn gpu_cc() -> Option<(u32, u32)> {
    Some(open_gpu()?.info().unwrap().cc)
}

/// The device `gpu` and `gpu_cc` open: None (said so) if there is none and
/// AXON_SKIP_GPU_TESTS is set, a panic if it isn't.
fn open_gpu() -> Option<crate::cuda::Gpu> {
    match crate::cuda::Gpu::open() {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("AXON_SKIP_GPU_TESTS").is_some() => {
            eprintln!("skipping: no usable GPU ({e}) and AXON_SKIP_GPU_TESTS is set");
            None
        }
        Err(e) => {
            panic!("no usable GPU: {e}. Set AXON_SKIP_GPU_TESTS=1 to skip the tests that need one.")
        }
    }
}

/// Take the GPU test lock for the rest of this thread (see `gpu`).
/// Re-entrant: a thread already holding it does nothing.
fn serialize_gpu(g: &crate::cuda::Gpu) {
    use std::cell::RefCell;
    use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
    use std::time::{Duration, Instant};
    static LOCK: Mutex<()> = Mutex::new(());
    /// The holder: its thread's name and when it took the lock.
    static HOLDER: Mutex<Option<(String, Instant)>> = Mutex::new(None);
    static ON: OnceLock<bool> = OnceLock::new();
    /// The lock's guard; clears `HOLDER` before releasing it.
    struct Held(#[allow(dead_code)] MutexGuard<'static, ()>);
    impl Drop for Held {
        fn drop(&mut self) {
            *HOLDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
    thread_local!(static HELD: RefCell<Option<Held>> = const { RefCell::new(None) });
    let on = *ON.get_or_init(|| {
        let total = g.info().map_or(u64::MAX, |i| i.total_bytes);
        let on = std::env::var("AXON_TEST_GPU_SERIAL").as_deref() != Ok("0");
        if on {
            // Straight to stderr: libtest captures eprintln! inside tests.
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "testutil: GPU has {:.2} GiB: serializing GPU tests (AXON_TEST_GPU_SERIAL=0 to disable)",
                total as f64 / (1u64 << 30) as f64
            );
        }
        on
    });
    if !on || HELD.with(|h| h.borrow().is_some()) {
        return;
    }
    let limit = Duration::from_secs(
        std::env::var("AXON_TEST_GPU_LOCK_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2700),
    );
    let guard = loop {
        match LOCK.try_lock() {
            Ok(g) => break g,
            Err(TryLockError::Poisoned(e)) => break e.into_inner(),
            Err(TryLockError::WouldBlock) => {}
        }
        let held = HOLDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((who, since)) = held
            && since.elapsed() > limit
        {
            panic!(
                "the GPU test lock has been held by thread '{who}' for over {} s \
                 (AXON_TEST_GPU_LOCK_TIMEOUT): a thread spawned by a GPU test calling \
                 testutil::gpu() while its parent holds the lock? (that never returns)",
                limit.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let me = std::thread::current();
    *HOLDER.lock().unwrap_or_else(|e| e.into_inner()) =
        Some((me.name().unwrap_or("?").to_string(), Instant::now()));
    HELD.with(|h| *h.borrow_mut() = Some(Held(guard)));
}

/// Two GPU tests never hold the GPU at once, whatever the card (unless
/// AXON_TEST_GPU_SERIAL=0): the second waits for the first's thread to end.
#[test]
fn gpu_tests_never_overlap() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    if std::env::var("AXON_TEST_GPU_SERIAL").as_deref() == Ok("0") {
        return;
    }
    let (held, first_in) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|s| {
        s.spawn(|| {
            let Some(_g) = gpu() else {
                first_in.store(true, Ordering::SeqCst);
                return;
            };
            held.store(true, Ordering::SeqCst);
            first_in.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(300));
            held.store(false, Ordering::SeqCst);
            // The lock goes when this thread ends, just after.
        });
        while !first_in.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        s.spawn(|| {
            if gpu().is_some() {
                assert!(
                    !held.load(Ordering::SeqCst),
                    "a second GPU test got the GPU while the first held it"
                );
            }
        });
    });
}

#[test]
fn gpu_lock_is_reentrant() {
    let (Some(_a), Some(_b)) = (gpu(), gpu()) else {
        return;
    };
}

/// The gpt-oss test model (`AXON_TEST_GPTOSS` overrides it):
/// ggml-org/gpt-oss-20b-GGUF's MXFP4 file (12.1 GB, sha256 27cd6c43...).
/// Optional: None, with a note, when it's missing. Mapped, never copied.
pub const GPTOSS_MODEL: &str = "models/gpt-oss-20b-MXFP4.gguf";

pub fn gptoss_model_path() -> Option<PathBuf> {
    let path = match std::env::var_os("AXON_TEST_GPTOSS") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join(GPTOSS_MODEL),
    };
    present(&path, IfMissing::Skip(" (optional)")).then_some(path)
}

/// The gpt-oss test model (`gptoss_model_path`), or None to skip.
pub fn gptoss_model() -> Option<Model> {
    let path = gptoss_model_path()?;
    Some(gguf::load_with(path.to_str().expect("utf-8 path"), Some(false)).expect("load gpt-oss"))
}

#[cfg(test)]
mod load_tests {
    /// The test loaders follow the product's CPU load policy
    /// (`gguf::load`, `model::cpu_copy_wish`): the dense test models repack,
    /// so they're mapped, and a MoE model is always mapped. Then the one
    /// explicit test of the copy path the tests no longer take by default:
    /// `load_with(_, Some(true))` copies, and `load_with(_, None)` copies a
    /// small file (under 60% of the RAM available); each holds the mapped
    /// model's bytes. `mistral_model()` (4.4 GB, optional) isn't loaded
    /// here: it goes through the same `gguf::load`.
    #[test]
    fn loaders_map_as_the_product_does() {
        let Some(p) = super::model_path() else {
            return;
        };
        // A model that reads its matrices in place is copied by the product
        // too (when it fits): only the ones that repack must be mapped.
        let dense = |m: Option<crate::gguf::Model>, what: &str| match m {
            None => eprintln!("{what}: model not present, not checked"),
            Some(_) if std::env::var_os("AXON_MMAP").is_some() => {
                eprintln!("{what}: AXON_MMAP is set, not checked")
            }
            Some(m) if crate::model::reads_matrices_in_place(&m) => {
                eprintln!("{what}: reads in place (the product copies it too), not checked")
            }
            Some(m) => assert!(m.file_backed(), "{what}: copied, not mapped"),
        };
        dense(super::model(), "model()");
        dense(super::model_with(None), "model_with(None)");
        dense(super::qwen3_model(), "qwen3_model()");
        dense(super::llama_model(), "llama_model()");
        dense(super::gemma3_model(), "gemma3_model()");
        // load_moe maps whatever it's given (the 0.5B: a file the copy path
        // would copy), and gguf::load maps a MoE model.
        assert!(super::load_moe(&p).unwrap().file_backed());
        if let Some(mp) = super::moe_model_path(false) {
            for m in [
                super::load_moe(&mp),
                crate::gguf::load(mp.to_str().unwrap()),
            ] {
                assert!(m.unwrap().file_backed(), "{}: copied", mp.display());
            }
        }
        // The copy path, explicitly, one copy at a time.
        let path = p.to_str().unwrap();
        let mapped = crate::gguf::load(path).unwrap();
        let mut copies: Vec<Option<bool>> = vec![Some(true)];
        if std::env::var_os("AXON_MMAP").is_some() {
            eprintln!("load_with(_, None): AXON_MMAP is set, not checked");
        } else if crate::gguf::mem_available().is_some_and(|a| a > 4 << 30) {
            copies.push(None);
        } else {
            eprintln!("load_with(_, None): 4 GB or less available, not checked");
        }
        for copy in copies {
            let c = crate::gguf::load_with(path, copy).unwrap();
            assert!(
                !c.file_backed(),
                "{copy:?}: the copy path copies a small file"
            );
            assert_eq!(c.tensors.len(), mapped.tensors.len());
            for t in &mapped.tensors {
                assert!(
                    c.tensor_data(t) == mapped.tensor_data(t),
                    "{}: copy != mapping",
                    t.name
                );
            }
        }
    }

    /// A test model from the default loader (`gguf::load`, which maps it
    /// now) refuses a released tensor on its file mapping too, as the copy
    /// it used to be did (`Model::strict_release`); an explicit mapped load
    /// (`load_with(_, Some(false))`) reads it back, as before.
    #[test]
    fn released_tensor_refused_on_a_mapping() {
        let Some(p) = super::model_path() else {
            return;
        };
        let m = crate::gguf::load(p.to_str().unwrap()).unwrap();
        assert!(m.file_backed());
        let t = (m.tensors.iter())
            .find(|t| t.name == "blk.0.ffn_down.weight")
            .unwrap();
        m.release(t);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.tensor_data(t).len()));
        assert!(r.is_err(), "a released tensor was readable on the mapping");
        let explicit = crate::gguf::load_with(p.to_str().unwrap(), Some(false)).unwrap();
        let before = explicit.tensor_data(t).to_vec();
        explicit.release(t);
        assert_eq!(
            explicit.tensor_data(t),
            &before[..],
            "explicit mapping reads it back"
        );
        // A rewritten tensor (llama's q/k rows, reordered into a side copy
        // at load): readable after load, refused once released, as on the
        // copy (where it was rewritten in place and reads zeros).
        if let Some(l) = super::llama_model() {
            assert!(l.file_backed());
            let q = (l.tensors.iter())
                .find(|t| t.name == "blk.0.attn_q.weight")
                .unwrap();
            assert!(!l.tensor_data(q).is_empty(), "q before release");
            l.release(q);
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| l.tensor_data(q).len()));
            assert!(r.is_err(), "a released rewritten tensor was readable");
            let k = (l.tensors.iter())
                .find(|t| t.name == "blk.0.attn_k.weight")
                .unwrap();
            assert!(!l.tensor_data(k).is_empty(), "k untouched");
        }
        // Its neighbours are not refused.
        let u = (m.tensors.iter())
            .find(|t| t.name == "blk.0.attn_q.weight")
            .unwrap();
        assert!(!m.tensor_data(u).is_empty());
    }
}
