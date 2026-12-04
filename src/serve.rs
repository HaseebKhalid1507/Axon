//! `axon serve`: an OpenAI-compatible HTTP server (stages S1 and S2-lite
//! of specs/r4-serve.md: on the GPU, many requests decode together,
//! `engine.rs`; on the CPU or a split, one request at a time).
//!
//! Threads: the acceptor (the caller of `run`), one per connection (HTTP
//! parsing, JSON, tokenizing the prompt, writing the response or the SSE
//! stream), and the engine, which owns the model and its one KV cache (the
//! GPU handle is `!Send`: everything that touches the backend stays on that
//! thread). Connections hand the engine a `Job` over a channel and get
//! `Event`s back on one of their own; the engine runs jobs in arrival order:
//! a job alone through `generate` exactly as `axon gen` / `axon chat` do,
//! several together in batched steps over KV slots (`engine.rs`), each
//! with the tokens it would get alone.
//!
//! The engine detokenizes and matches stop strings itself, so it stops at a
//! stop string on the token that completes it and counts tokens exactly;
//! per token that is a few microseconds next to a forward pass.
//!
//! Prefix reuse: the engine remembers which tokens the cache holds (`hist`).
//! A request whose prompt starts with some of them (a chat follow-up resends
//! the conversation; requests sharing a system prompt) feeds only the rest.
//! Exact: a token's cache rows depend only on the tokens before it, and the
//! backends give the same bits however a prompt is split into batches (the
//! contract `axon chat` relies on).
//!
//! Cancelling: a client that goes away (a failed write, or EOF seen while
//! waiting) sets the job's flag; the engine checks it between prefill
//! batches and before every token, so generation stops within one step.
//!
//! Failure: a panic in the engine (CUDA errors panic, and are sticky) is
//! logged and the process exits with code 70 for a supervisor to restart
//! it, instead of answering 500 forever while /health says ok.

pub mod api;
mod engine;
pub mod http;
mod ollama;
pub mod ops;
mod prefix;
mod responses;
mod tier;
pub mod tools;

use crate::chat::{self, Format, Framing, special};
use crate::cuda::qwen2::CacheKv;
use crate::cuda::qwen2::experts::GpuExperts;
use crate::kv::KvType;
use crate::lm::{Backend, BackendCache, BatchLm, Device, Inner, Lm};
use crate::numerics::Numerics;
use crate::sample::{SampleArgs, SampleCfg, Sampler};
use crate::spec::PromptLookup;
use crate::tokenizer::{Tokenizer, Utf8Stream};
use crate::{GenOpts, generate};
use api::{ApiError, Message, Prompt, Role, StopMatcher, Usage};
use engine::{Batch, Seq};
use http::{Conn, Peer, Request};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

/// Most open connections (default). One more closes the connection that
/// has waited longest for a request (`Shared::waiting`), or if every one is
/// busy with a request, is answered 503 and closed.
pub const MAX_CONNS: usize = 256;
/// Most requests waiting for the engine (default); more are answered 503.
pub const MAX_QUEUE: usize = 128;
/// Most requests decoded together on the GPU (default, `--parallel`).
pub const PARALLEL: usize = 8;
/// An idle keep-alive connection is closed after this long, and a request
/// must arrive within it once started.
const IDLE: Duration = Duration::from_secs(30);
/// A client that doesn't take a response's bytes for this long is dropped
/// (its generation cancelled).
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
/// How often a connection waiting for tokens checks that its client is
/// still there (a closed socket otherwise shows only at the next write).
const POLL: Duration = Duration::from_millis(200);
/// `linger`: longest wait, most bytes dropped.
const LINGER: Duration = Duration::from_secs(2);
const LINGER_BYTES: usize = 4 << 20;
/// `--slot-idle-ms` at least: delayed ACKs (40-200 ms) and retransmit
/// backoff on a lossy link pause a live client's acknowledgements.
pub const MIN_SLOT_IDLE_MS: u64 = 1000;
/// Most bytes the acceptor drops from a connection it answers 503.
const ACCEPT_DRAIN: usize = 64 << 10;

/// `axon serve`'s settings.
pub struct Opts {
    pub path: String,
    /// The model's id (/v1/models, a request's `model`) when it isn't
    /// `path`'s file stem: the name `axon serve` was given when `axon pull`
    /// resolved it to `path` (an alias, OWNER/REPO/FILE.gguf, a pulled
    /// file's name), so a client asks for the model by the name it was
    /// served as. None (a path): the stem.
    pub name: Option<String>,
    pub host: String,
    pub port: u16,
    pub device: Device,
    pub gpu_layers: Option<usize>,
    /// A MoE model's experts resident on the GPU (`--gpu-experts N|auto`;
    /// None: AXON_GPU_EXPERTS, else 0). With a slot pool (an explicit
    /// --parallel N > 1) they are placed after its pages.
    pub gpu_experts: Option<GpuExperts>,
    pub kv: KvType,
    pub ctx: Option<usize>,
    pub max_draft: usize,
    /// A draft model guesses the tokens (draft.rs), if `max_draft` > 0.
    pub draft_model: Option<String>,
    /// Sampling flags: the default for fields a request leaves out.
    pub sample: SampleArgs,
    /// Qwen3: answer without reasoning unless a request asks for it.
    pub no_think: bool,
    /// Qwen3: leave `<think>...</think>` in `content` instead of moving it
    /// to `reasoning_content`.
    pub think_inline: bool,
    /// Another name the model answers to.
    pub alias: Option<String>,
    /// Print a line per request on stderr.
    pub log: bool,
    /// Most tokens a request may generate (None: up to the context).
    pub max_tokens: Option<usize>,
    /// `Access-Control-Allow-Origin` for every response, and CORS
    /// preflights answered (None: no CORS headers).
    pub cors: Option<String>,
    pub max_conns: usize,
    pub max_queue: usize,
    /// Most requests decoded together (continuous batching, GPU only);
    /// 1: one at a time.
    pub parallel: usize,
    /// `--parallel` was given (not the default): a backend that can't batch
    /// is then an error, not a quiet one-at-a-time.
    pub parallel_set: bool,
    /// Positions per slot at most (None: the context; tests shrink the pool
    /// with it).
    pub slot_ctx: Option<usize>,
    /// A paged pool's KV pages (None: AXON_KV_PAGES, else as many as fit;
    /// tests squeeze the pool with it).
    pub kv_pages: Option<usize>,
    /// Shared prefix KV pages on or off (None: AXON_SHARE_KV, `share_env`:
    /// "0" off, the kill switch, "1" on, unset or empty the default, on
    /// unless fast kernels run, `share_on`; a paged pool only).
    pub share: Option<bool>,
    /// Tool calls streamed as they are generated on OpenAI's APIs (None:
    /// AXON_TOOL_STREAM, on unless "0"; #260).
    pub tool_stream: Option<bool>,
    /// Paged KV on or off (None: AXON_PAGED_KV; tests force reserved slots
    /// with Some(false)).
    pub paged: Option<bool>,
    /// Generated tokens a paged admission reserves pages for (None: the
    /// engine's GROW_TOKENS; tests set 0 to force preemption).
    pub kv_grow: Option<usize>,
    /// Tests: how long the engine waits after it says it's ready (its
    /// placement done, the pool made), before its loop's first turn (None:
    /// it doesn't): a request in that window sees what `start` left
    /// (`serve_slots_at_start`).
    pub ready_hold: Option<Duration>,
    /// Prompt tokens a batched step feeds at least while requests decode
    /// (`--prefill-chunk`; 0: prompts fed whole): a long prompt prefills in
    /// chunks between the running requests' steps.
    pub prefill_chunk: usize,
    /// A step's target wall time while requests decode, in ms
    /// (`--step-ms`, alias `--prefill-ms`; 0: `prefill_chunk` tokens): the
    /// chunk tokens are what fits beside the rows at the measured cost
    /// (`engine::StepCost`).
    pub step_ms: usize,
    /// Admission order, age bound, lanes, pinned step tokens, legacy
    /// budgets (`--admit-order`, `--admit-age-ms`, `--prefill-lanes`,
    /// `--step-tokens`, AXON_STEP_COST).
    pub sched: engine::Sched,
    /// `--rope-scaling yarn` and friends (rope.rs).
    pub rope: crate::rope::RopeArgs,
    /// `--api-key` / AXON_API_KEY: every route but /health (and CORS
    /// preflights) needs `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// `--max-prompt-tokens`: longer prompts are refused (400) before
    /// prefill. Counts the whole rendered prompt: the chat template's
    /// tokens and the tool schemas too; exactly N is allowed.
    pub max_prompt_tokens: Option<usize>,
    /// `--slot-idle-ms`: a stream whose client stops reading for this long
    /// is cancelled (its slot freed), as if it had disconnected. The CLI
    /// refuses less than `MIN_SLOT_IDLE_MS` (tests use less).
    pub slot_idle_ms: Option<u64>,
    /// `--cache-ram`: the KV RAM tier's size (serve/tier.rs; 0: off, the
    /// default; `auto` is the smaller of 4 GiB and a quarter of the RAM
    /// available after the model, off under a binding cgroup limit). Not on
    /// by default until #233 and #234 are fixed (11-13: its A/B failed the
    /// 2 % rule on a 4090, and its first request waited for the pinning).
    pub cache_ram: tier::CacheRam,
    /// How its page-locked memory is taken (AXON_KV_RAM_ALLOC).
    pub cache_ram_alloc: tier::Alloc,
    /// `--numerics` (`crate::numerics`), or `--datacenter`'s fast: the
    /// whole server's (every slot's cache is one mode's), in its identity.
    pub numerics: Numerics,
    /// Constrained tool calls (`crate::constrain`) on or off (None:
    /// AXON_CONSTRAIN, `constrain::env`: on unless "0"; `--no-constrain` is
    /// Some(false)).
    pub constrain: Option<bool>,
    /// Their stall rule's window (`constrain::Stall`): None the default,
    /// `Stall::DEFAULT`; no flag sets it (the tests set small ones, so a
    /// call stalls in a few tokens).
    pub constrain_stall: Option<crate::constrain::Stall>,
    /// Ending the reply at a held call that stalls (the call cut off
    /// there), on or off (None: AXON_CONSTRAIN_STALL, `constrain::
    /// stall_env`: on unless "0"). Off, a call in a loop runs to
    /// `max_tokens`; its name and JSON are still held.
    pub constrain_closer: Option<bool>,
}

/// What `axon serve --datacenter` implies (the ADR's §4.5 bundle): today
/// only the fast numerics mode. An explicit `--numerics` wins over it,
/// before or after it on the command line, so a datacenter can serve
/// exact. Later the bundle grows (tensor parallel, FP8 weights, NCCL) as
/// those exist; `--datacenter` names the deployment, not a mode, so the
/// numerics flag doesn't have to.
pub fn datacenter_numerics(datacenter: bool, explicit: Option<Numerics>) -> Numerics {
    match (explicit, datacenter) {
        (Some(n), _) => n,
        (None, true) => Numerics::Fast,
        (None, false) => Numerics::Exact,
    }
}

/// The chat framing `axon chat` uses (chat.rs: ChatML, or Llama 3's
/// headers), for whole message lists.
pub struct Template {
    fr: Framing,
    /// Qwen3: `<think>`, `</think>`, and the empty reasoning block
    /// `enable_thinking: false` opens a reply with.
    think: Option<(u32, u32, Vec<u32>)>,
    /// Used when the messages don't start with a system message: the
    /// template's (`chat::default_system`: Qwen2.5's, Qwen2's; Qwen1.5's,
    /// Qwen3's and Llama 3's have none).
    default_system: Option<String>,
    /// Whether the template renders tools (`<tool_call>` in ChatML, Llama
    /// 3.1's `ipython`; harmony always), or the file has no template.
    pub(crate) tools: bool,
}

impl Template {
    /// None if the vocabulary has no chat markers (no chat endpoint). The
    /// details come from the model file's own template
    /// (`Framing::from_model`, `chat::default_system`).
    pub fn new(tok: &Tokenizer, m: &crate::gguf::Model) -> Option<Template> {
        let fr = Framing::from_model(tok, m)?;
        let tools = chat::chat_template(m).is_none_or(|t| match fr.format {
            Format::ChatMl => t.contains("<tool_call>"),
            Format::Llama3 { .. } => t.contains("ipython"),
            _ => true,
        });
        let think = match (special(tok, "<think>"), special(tok, "</think>")) {
            (Some(open), Some(close)) => {
                Some((open, close, tok.encode_special("<think>\n\n</think>\n\n")))
            }
            _ => None,
        };
        Some(Template {
            fr,
            think,
            default_system: chat::default_system(m),
            tools,
        })
    }

    /// Any of these ends a reply (`axon chat`'s set).
    pub fn stop(&self) -> &[u32] {
        &self.fr.stop
    }

    /// The prompt for `msgs`: the system block (a leading system message,
    /// else the default one; Llama 3 always has one), each message framed,
    /// then the assistant's opening (with the empty reasoning block if
    /// `no_think` and the model thinks), as `axon chat` frames a
    /// conversation. An earlier reply of a thinking model is kept as the
    /// framing's `think_strip` says (its text after `</think>`, as the
    /// template and `axon chat` render it).
    pub fn render(&self, tok: &Tokenizer, msgs: &[Message], no_think: bool) -> Vec<u32> {
        let (system, rest) = match msgs.split_first() {
            Some((m, rest)) if m.role == Role::System => (Some(m.content.as_str()), rest),
            _ => (self.default_system.as_deref(), msgs),
        };
        let mut t = self.fr.system(tok, system);
        for (i, m) in rest.iter().enumerate() {
            let strip = self.think.as_ref().and(self.fr.think_strip);
            let text = match (m.role, strip) {
                (Role::Assistant, Some(how)) => how.apply(&m.content),
                _ => &m.content,
            };
            // Mistral's first user message carries the system message
            // (llama.cpp's mistral-v3 placement; mistral_common V2/V3 and HF's
            // v0.3 template use the last user message: chat.rs module doc).
            t.extend(match (i, m.role) {
                (0, Role::User) => self.fr.frame_first(tok, "user", system, text, None),
                _ => self.fr.frame(tok, m.role.name(), text, None),
            });
        }
        t.extend(self.fr.opening(tok, "assistant"));
        if no_think && let Some((_, _, empty)) = &self.think {
            t.extend_from_slice(empty);
        }
        t
    }

    pub fn thinks(&self) -> bool {
        self.think.is_some()
    }
}

/// The prompt `/v1/chat/completions` runs for the request `body`, rendered as
/// `completion` renders it with the server's defaults: thinking on unless
/// the body's `chat_template_kwargs` turns it off, tools through
/// `tools::render`, the framing `Template::new` reads from the model file.
/// `axon logits` prints it for AXON_LOGITS_CHAT=FILE, so scripts/golden.py
/// can hold the chat framing against llama.cpp's template, token by token.
pub fn chat_prompt(
    tok: &Tokenizer,
    m: &crate::gguf::Model,
    body: &[u8],
) -> Result<Vec<u32>, String> {
    let g = api::parse(body, true).map_err(|e| e.msg)?;
    let Prompt::Chat { messages, no_think } = &g.prompt else {
        return Err("not a chat request".into());
    };
    // No framing: the reason `completion` gives (without its /v1/completions hint).
    let t = Template::new(tok, m).ok_or_else(|| match Framing::bad_end(tok) {
        Some(why) => format!("this model has no chat framing: {why}"),
        None => "this model has no chat tokens (ChatML, Llama 3, Mistral or Gemma)".to_string(),
    })?;
    let no_think = no_think.unwrap_or(false) && t.thinks();
    match &g.tools {
        None => Ok(t.render(tok, messages, no_think)),
        Some(tr) => tools::render(&t, tok, tr, no_think)
            .map(|r| r.ids)
            .map_err(|e| e.msg),
    }
}

/// What a connection asks the engine for.
struct Job {
    prompt: Vec<u32>,
    /// At most this many tokens (the context's room already counted).
    n_gen: usize,
    sample: Option<SampleCfg>,
    stop_ids: Vec<u32>,
    stops: Vec<String>,
    /// Route `<think>...</think>` (these ids) to reasoning.
    think: Option<(u32, u32)>,
    /// gpt-oss (harmony): the analysis channel to reasoning, the final
    /// channel to content, the markers nowhere.
    channels: Option<chat::Channels>,
    /// Harmony with tools: stream calls (`TextOut::stream_calls`).
    stream_calls: bool,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<Event>,
    id: u64,
    /// When it was queued (GET /slots: its age).
    arrived: Instant,
    /// Its prompt's block keys (`block_keys`), worked out at most once.
    keys: std::cell::OnceCell<Vec<crate::kvstore::Key>>,
    /// Constrained decoding (`crate::constrain`): the request's state, which
    /// goes with it (alone, into the batch, preempted and fed again).
    constraint: Option<crate::constrain::Constraint>,
}

impl Job {
    /// The chain keys of its prompt's whole blocks below its last token
    /// (`kvstore::keys`): what the prefix index walks. Worked out once, so
    /// admission's probes, which can look at a waiting request on every
    /// engine iteration, don't hash the prompt again each time (#214).
    fn block_keys(&self) -> &[crate::kvstore::Key] {
        self.keys.get_or_init(|| {
            let last = self.prompt.len().saturating_sub(1);
            crate::kvstore::keys(&self.prompt[..last])
        })
    }
}

enum Event {
    Text { content: String, reasoning: String },
    Done { usage: Usage, finish: &'static str },
    Error(String),
}

/// What the connection threads share.
struct Shared {
    /// Set once the model is loaded; until then generation and /health
    /// answer 503.
    model: OnceLock<Loaded>,
    model_id: String,
    alias: Option<String>,
    /// The model file (ollama.rs: its size and date).
    path: String,
    no_think: bool,
    think_inline: bool,
    /// Tool calls streamed on OpenAI's APIs (`Opts::tool_stream`).
    tool_stream: bool,
    sample: SampleArgs,
    max_tokens: Option<usize>,
    /// The `extra` header lines of every response (CORS).
    extra: String,
    cors: bool,
    max_conns: usize,
    /// Server start, for /v1/models.
    created: u64,
    /// Bounded: a full queue is a 503, never unbounded memory.
    jobs: mpsc::SyncSender<Job>,
    conns: AtomicUsize,
    next_id: AtomicU64,
    stop: Arc<AtomicBool>,
    /// Connections waiting for (or in the middle of receiving) a request,
    /// or lingering after an error, oldest first: (connection id, a handle
    /// to shut it down). At the connection limit a new connection closes
    /// the first one, so idle or trickling sockets (slow-loris) can't lock
    /// everyone out for the `IDLE` timeout. Taking an entry off the list
    /// (here, or by its own thread once a request has arrived) is the one
    /// decision under this lock: a thread that finds its entry already
    /// gone was evicted and doesn't serve the request it may just have
    /// read (its client sees the connection closed, as for any idle
    /// keep-alive connection a server closes; a non-idempotent request
    /// sent at that instant is lost, which only happens at the limit). A
    /// request whose thread took its entry first is never evicted. Each
    /// connection holds a second fd for this handle (2 per connection:
    /// with --max-conns N, allow ~2N fds in `ulimit -n`).
    waiting: WaitList,
    next_conn: AtomicU64,
    /// `Server::queued`.
    queued: Arc<AtomicU64>,
    /// `Server::generated`.
    generated: Arc<AtomicU64>,
    /// `Opts::api_key`.
    api_key: Option<String>,
    max_prompt_tokens: Option<usize>,
    slot_idle: Option<Duration>,
    metrics: Arc<ops::Metrics>,
    log: bool,
    /// Tests: `Server::hold`.
    #[cfg(test)]
    hold: Hold,
}

/// Tests (`Server::hold`): while on, a connection thread that has answered
/// a request waits here, between its response and whatever follows it, so
/// a test can look at the server (/metrics) at that instant.
#[cfg(test)]
#[derive(Default)]
struct Hold(std::sync::Mutex<bool>, std::sync::Condvar);

#[cfg(test)]
impl Hold {
    fn set(&self, on: bool) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = on;
        self.1.notify_all();
    }

    /// Wait while on (at most 30 s: a test that fails while holding must
    /// not wedge its threads forever).
    fn here(&self) {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .1
            .wait_timeout_while(g, Duration::from_secs(30), |on| *on);
    }
}

/// `Shared::waiting`: (connection id, a handle to shut it down), oldest first.
#[derive(Default)]
struct WaitList(std::sync::Mutex<Vec<(u64, Arc<TcpStream>)>>);

impl WaitList {
    /// Close the connection that has waited longest for a request, if
    /// any. Its thread sees the end of the stream and exits.
    fn evict_oldest(&self) -> bool {
        let mut w = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if w.is_empty() {
            return false;
        }
        let (_, s) = w.remove(0);
        let _ = s.shutdown(std::net::Shutdown::Both);
        true
    }

    /// Register connection `id` as waiting (`Some`) or take it off the
    /// list (`None`). Returns whether it was on the list: false after a
    /// `None` means `evict_oldest` took it (and shut it down) first.
    fn set(&self, id: u64, s: Option<&Arc<TcpStream>>) -> bool {
        let mut w = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let n = w.len();
        w.retain(|(i, _)| *i != id);
        let was = w.len() != n;
        if let Some(s) = s {
            w.push((id, s.clone()));
        }
        was
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

/// Decrements the connection count however the connection's thread ends.
struct ConnGuard<'a>(&'a AtomicUsize);

impl Drop for ConnGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Shared {
    fn serves(&self, model: &str) -> bool {
        model == self.model_id || self.alias.as_deref() == Some(model)
    }

    /// The names the model answers to.
    fn names(&self) -> Vec<&str> {
        std::iter::once(self.model_id.as_str())
            .chain(self.alias.as_deref())
            .collect()
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The engine's side of the text: detokenizing, the reasoning split, stop
/// strings.
struct TextOut<'t> {
    tok: &'t Tokenizer,
    utf8: Utf8Stream,
    think: Option<(u32, u32)>,
    channels: Option<chat::Channels>,
    /// Inside `<think>...</think>`.
    reasoning: bool,
    /// Before the first token (a thinking reply opens with `<think>`).
    first: bool,
    /// Drop newlines until the next other character.
    strip_nl: bool,
    stop: StopMatcher,
    /// Harmony with tools: the reply's call (`TextOut::harmony`).
    call: CallState,
    /// Counts dropped calls (`axon_tool_calls_dropped_total`).
    metrics: Option<Arc<ops::Metrics>>,
    /// Harmony with tools: stream a call's arguments as they come (#260;
    /// the job's `stream_calls`), framed once they open with `{`.
    stream_calls: bool,
}

/// A harmony reply's call, as `TextOut` reads it.
#[derive(Default)]
enum CallState {
    #[default]
    None,
    /// Open: its recipient, its arguments' text so far, their scan, and
    /// whether its frame went out (stream mode: its arguments opened with
    /// `{`, and it is a call whatever follows).
    Open(String, String, tools::ArgScan, bool),
    /// Made: the reply is over.
    Done,
}

impl TextOut<'_> {
    /// One more token: (content, reasoning, a stop string was hit).
    fn push(&mut self, id: u32) -> (String, String, bool) {
        let first = std::mem::replace(&mut self.first, false);
        if let Some(mut ch) = self.channels.take() {
            let r = self.harmony(&mut ch, id);
            self.channels = Some(ch);
            return r;
        }
        if let Some((open, close)) = self.think {
            if first && id == open {
                self.reasoning = true;
                self.strip_nl = true;
                return Default::default();
            }
            if self.reasoning && id == close {
                self.reasoning = false;
                self.strip_nl = true;
                return (String::new(), self.utf8.finish(), false);
            }
        }
        let mut s = self.utf8.push(&self.tok.decode_bytes(&[id]));
        if self.strip_nl {
            s = s.trim_start_matches('\n').to_string();
            self.strip_nl = s.is_empty();
        }
        if self.reasoning {
            return (String::new(), s, false);
        }
        let (c, hit) = self.stop.push(&s);
        (c, String::new(), hit)
    }

    /// A harmony reply's token. With tools, the content goes out escaped
    /// for the tools parser and the call framed out of band
    /// (`tools::harmony_text`). A call is read from the special tokens that
    /// delimit it (`Channels`) and held until it is decided: it is made as
    /// soon as its arguments are a whole JSON object, which ends the reply
    /// (one call per reply; nothing valid follows an object's `}`). Ended
    /// any other way (its marker, a header, the token limit) with arguments
    /// that aren't an object, it is no call, and its text is reasoning, as
    /// the commentary channel's is without tools. Stop strings don't apply
    /// to a call.
    fn harmony(&mut self, ch: &mut chat::Channels, id: u32) -> (String, String, bool) {
        let bytes = self.tok.decode_bytes(&[id]);
        let tools = ch.tools();
        // A call the prompt opened (tool_choice) opens first.
        let mut c = self.call_open(ch);
        let was = ch.call().is_some();
        let part = ch.push(id, &bytes);
        // The reply's first role section, once it is the answer (no header).
        let released = ch.take_released();
        let now = ch.call().is_some();
        if was && now && matches!(self.call, CallState::Open(..)) {
            let t = self.utf8.push(&bytes);
            let closed = self.call_push(&t);
            c.push_str(&self.call_stream(&t));
            if closed && let Some(f) = self.call_made() {
                c.push_str(&f);
                return (c, String::new(), true);
            }
            return (c, String::new(), false);
        }
        let mut r = String::new();
        if !now && matches!(self.call, CallState::Open(..)) {
            let t = self.utf8.finish();
            let closed = self.call_push(&t);
            c.push_str(&self.call_stream(&t));
            if closed && let Some(f) = self.call_made() {
                c.push_str(&f);
                return (c, r, true);
            }
            match self.call_cut() {
                Some(f) => c.push_str(&f),
                None => r = self.call_dropped(),
            }
        }
        if ch.ended() {
            // `<|call|>`: the reply is over.
            return (c, r, true);
        }
        c.push_str(&self.call_open(ch));
        match part {
            chat::Part::Hidden => match released {
                // Cut by `<|end|>` / `<|start|>`: the answer, whole.
                Some(u) => {
                    let mut t = self.utf8.push(&u);
                    t.push_str(&self.utf8.finish());
                    let (a, hit) = self.stop.push(&t);
                    c.push_str(&tools::harmony_text(&a));
                    (c, r, hit)
                }
                None => (c, r, false),
            },
            chat::Part::Reasoning => {
                r.push_str(&self.utf8.push(&bytes));
                (c, r, false)
            }
            chat::Part::Answer => {
                // Text held while it might have been a header comes out
                // with the token that showed it isn't.
                let b = released.unwrap_or(bytes);
                let (a, hit) = self.stop.push(&self.utf8.push(&b));
                if tools {
                    c.push_str(&tools::harmony_text(&a));
                } else {
                    c.push_str(&a);
                }
                (c, r, hit)
            }
        }
    }

    /// Opens the call `ch` is in, once per reply; the content held for stop
    /// strings goes out first.
    fn call_open(&mut self, ch: &chat::Channels) -> String {
        match ch.call() {
            Some(to) if matches!(self.call, CallState::None) => {
                self.call =
                    CallState::Open(to.to_string(), String::new(), Default::default(), false);
                tools::harmony_text(&self.stop.finish())
            }
            _ => String::new(),
        }
    }

    /// More of the open call's arguments: whether they may now be whole
    /// (`ArgScan`: O(1) a byte, so a big argument costs one pass).
    fn call_push(&mut self, t: &str) -> bool {
        match &mut self.call {
            CallState::Open(_, args, scan, _) => {
                args.push_str(t);
                scan.feed(t)
            }
            _ => false,
        }
    }

    /// The open call's frame, if its arguments are a whole JSON object:
    /// parsed once, when the scan closes the top-level object.
    fn call_made(&mut self) -> Option<String> {
        let CallState::Open(to, args, scan, framed) = &mut self.call else {
            return None;
        };
        let a = args.trim();
        if !matches!(tools::parse_json(a), Some(tools::J::Obj(_))) {
            scan.kill();
            return None;
        }
        let f = if *framed {
            // Stream mode: its frame and arguments went out as they came.
            tools::HARMONY_CALL_END.to_string()
        } else {
            tools::harmony_call_open(to) + &tools::harmony_text(a) + tools::HARMONY_CALL_END
        };
        self.call = CallState::Done;
        Some(f)
    }

    /// Stream mode: what of the open call goes out with `t` (just added to
    /// its arguments): nothing until they open with `{`, then its frame
    /// and the arguments from that `{`, then each piece as it comes.
    fn call_stream(&mut self, t: &str) -> String {
        if !self.stream_calls {
            return String::new();
        }
        let CallState::Open(to, args, scan, framed) = &mut self.call else {
            return String::new();
        };
        if *framed {
            return tools::harmony_text(t);
        }
        let name = to.strip_prefix("functions.").unwrap_or(to);
        if !scan.began() || name.is_empty() {
            return String::new();
        }
        // Framed only where `call_made` parses from: what comes before the
        // `{` must be blanks its `trim` drops. (`ArgScan` skips any non-ASCII
        // byte there; with other text first the call is never made, so it
        // isn't framed: reasoning, as in decide-whole mode.)
        let at = args.find('{').unwrap_or(0);
        if !args[..at].trim().is_empty() {
            return String::new();
        }
        *framed = true;
        let a = &args[at..];
        tools::harmony_call_open(to) + &tools::harmony_text(a)
    }

    /// Stream mode: an open call whose frame went out ends without its
    /// arguments being a whole object (a header, its `<|call|>`, the token
    /// limit): still a call, so its end frame (the parser counts it in
    /// `axon_tool_calls_invalid_total`). None if its frame didn't go out.
    fn call_cut(&mut self) -> Option<String> {
        match self.call {
            CallState::Open(_, _, _, true) => {
                self.call = CallState::None;
                Some(tools::HARMONY_CALL_END.to_string())
            }
            _ => None,
        }
    }

    /// The open call isn't one: its text (reasoning). Counted, and logged
    /// with AXON_SERVE_DEBUG=1, so that "axon dropped it" can be told from
    /// "the model didn't call".
    fn call_dropped(&mut self) -> String {
        match std::mem::take(&mut self.call) {
            CallState::Open(to, args, _, _) => {
                if let Some(m) = &self.metrics {
                    m.tool_calls_dropped.fetch_add(1, Ordering::Relaxed);
                }
                if debug() {
                    eprintln!(
                        "axon serve: a call to {to} dropped: its arguments ({} bytes) are not a \
                         JSON object; returned as reasoning",
                        args.len()
                    );
                }
                args
            }
            other => {
                self.call = other;
                String::new()
            }
        }
    }

    /// The end of the output: what was held back. With tools, a reply that
    /// never opened a message (no channel header) and was still held (it
    /// might have been a header: `Channels::take_unheaded`) is the answer,
    /// as without.
    fn finish(&mut self) -> (String, String) {
        let Some(mut ch) = self.channels.take() else {
            return self.finish_text();
        };
        if !ch.tools() {
            self.channels = Some(ch);
            return self.finish_text();
        }
        let mut c = self.call_open(&ch);
        let mut r = String::new();
        if matches!(self.call, CallState::Open(..)) {
            // The reply ended inside the call (the token limit).
            let t = self.utf8.finish();
            let closed = self.call_push(&t);
            c.push_str(&self.call_stream(&t));
            let made = if closed { self.call_made() } else { None };
            match made {
                Some(f) => c.push_str(&f),
                None => match self.call_cut() {
                    Some(f) => c.push_str(&f),
                    None => r = self.call_dropped(),
                },
            }
        }
        let unheaded = ch.take_unheaded();
        self.channels = Some(ch);
        if let Some(u) = unheaded {
            let (a, _) = self.stop.push(&String::from_utf8_lossy(&u));
            c.push_str(&tools::harmony_text(&a));
        }
        let (t, r2) = self.finish_text();
        c.push_str(&tools::harmony_text(&t));
        (c, r + &r2)
    }

    fn finish_text(&mut self) -> (String, String) {
        let s = self.utf8.finish();
        if self.reasoning {
            return (self.stop.finish(), s);
        }
        let (mut c, hit) = self.stop.push(&s);
        if !hit {
            c.push_str(&self.stop.finish());
        }
        (c, String::new())
    }
}

/// The engine: the model, its one cache, and what the cache holds.
struct Engine<'a> {
    net: &'a Backend<'a>,
    tok: &'a Tokenizer,
    cache: BackendCache,
    /// The tokens whose rows the cache holds, from position 0.
    hist: Vec<u32>,
    max_draft: usize,
    /// Guesses from a draft model instead of prompt lookup.
    drafter: Option<crate::draft::ModelDrafter<Backend<'static>>>,
    log: bool,
    /// Tokens generated so far, all requests.
    generated: Arc<AtomicU64>,
    metrics: Arc<ops::Metrics>,
    /// The slot its cache is (with a pool: `Batch::lend_solo`'s; else 0).
    slot: usize,
    /// The KV RAM tier of its one cache (no pool; with one, `Batch` has
    /// it). None: off.
    tier: Option<tier::CacheTier>,
}

/// Run `f`; a panic in it (CUDA errors panic, and are sticky: every later
/// job would fail too, and the caches' contents are unknown) exits the
/// process (code 70, EX_SOFTWARE) for a supervisor to restart the server,
/// rather than answer 500 forever while /health says ok.
fn or_exit<T>(what: &str, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(t) => t,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("?");
            eprintln!(
                "axon serve: the engine failed on {what}: {msg}; exiting{}",
                share_hint()
            );
            std::process::exit(70);
        }
    }
}

/// AXON_SERVE_DEBUG=1: a line on stderr per request saying how its prompt
/// is prefilled (alone, the single-stream path, or in chunks in a slot);
/// benchmarks use it to tell the paths apart.
fn debug() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var_os("AXON_SERVE_DEBUG").is_some_and(|v| v == "1"))
}

/// AXON_TOOL_STREAM: tool calls streamed as they are generated on OpenAI's
/// APIs (#260), on unless "0", the kill switch: then every call goes out
/// whole once decided, as before #260.
fn tool_stream_env() -> bool {
    std::env::var_os("AXON_TOOL_STREAM").is_none_or(|v| v != "0")
}

/// The detokenizer and stop matcher of `job`'s reply.
/// A reply's finish: `stop` when a stop token or string ended it, else
/// `length` (its token limit cut it). A reply the stall rule ended
/// (`Constraint::cut`) is cut too: its call is cut off unclosed, so it
/// finishes `length`, as a call `max_tokens` cut does. Then Responses marks
/// it `incomplete` and ollama's `done_reason` is "length", and a client that
/// refuses a cut call refuses it: pi runs a call it repaired unless the
/// finish is `length` (Fable's review of #274, the lead's ruling of 11-17).
fn finish_reason(stopped: bool, constraint: Option<&crate::constrain::Constraint>) -> &'static str {
    match stopped && !constraint.is_some_and(|c| c.cut()) {
        true => "stop",
        false => "length",
    }
}

fn text_out<'t>(tok: &'t Tokenizer, job: &Job, metrics: &Arc<ops::Metrics>) -> TextOut<'t> {
    TextOut {
        tok,
        utf8: Utf8Stream::default(),
        think: job.think,
        channels: job.channels.clone(),
        reasoning: false,
        first: true,
        strip_nl: false,
        stop: StopMatcher::new(job.stops.clone()),
        call: CallState::None,
        metrics: Some(metrics.clone()),
        stream_calls: job.stream_calls,
    }
}

/// Whether `j` can run in a slot of `slot_ctx` positions (its prompt and
/// all it may generate).
fn fits_slot(j: &Job, slot_ctx: usize) -> bool {
    j.n_gen > 0 && j.prompt.len() + j.n_gen <= slot_ctx
}

/// When a request running alone (`Engine::job`) hands over to the batch:
/// as soon as a newly arrived request could join it.
struct Handover<'r> {
    jobs: &'r mpsc::Receiver<Job>,
    waiting: &'r mut VecDeque<Job>,
    /// The batch's positions per slot, if it has a free slot.
    slot_ctx: Option<usize>,
    /// Most requests to hold off the channel (the batch's slots).
    room: usize,
    /// Where `waiting` is published for GET /slots (`publish_waiting`).
    metrics: Arc<ops::Metrics>,
}

impl Handover<'_> {
    /// Take new requests (while none of those waiting fits a slot, up to
    /// `room`); whether one of them could run in a slot, and so should not
    /// wait for the one running alone.
    fn due(&mut self) -> bool {
        let Some(ctx) = self.slot_ctx else {
            return false;
        };
        let n = self.waiting.len();
        self.waiting.retain(|j| !j.cancel.load(Ordering::Relaxed));
        let mut changed = self.waiting.len() != n;
        while !self.waiting.iter().any(|j| fits_slot(j, ctx)) && self.waiting.len() < self.room {
            match self.jobs.try_recv() {
                Ok(j) => {
                    self.waiting.push_back(j);
                    changed = true;
                }
                Err(_) => break,
            }
        }
        // Requests taken in while one runs alone wait too (/slots).
        if changed {
            publish_waiting(&self.metrics, self.waiting);
        }
        self.waiting.iter().any(|j| fits_slot(j, ctx))
    }
}

impl<'a> Engine<'a> {
    fn run(&mut self, job: Job, ho: Option<Handover>) -> Option<Seq<'a>> {
        // With a pool, the batch's waiting list, which still lists the job
        // (#268): published again without it once its slot shows it busy,
        // so the server never looks idle with a request in it.
        if job.cancel.load(Ordering::Relaxed) {
            if let Some(ho) = &ho {
                publish_waiting(&self.metrics, ho.waiting);
            }
            return None;
        }
        let id = job.id;
        // It runs in slot `slot` (with a pool, the engine's cache is a
        // view of its rows; else the one cache, slot 0).
        self.metrics.publish_slot(
            self.slot,
            ops::SlotState {
                held: self.hist.len(),
                busy: true,
                request: Some((id, job.arrived)),
                pages: None,
            },
        );
        if let Some(ho) = &ho {
            publish_waiting(&self.metrics, ho.waiting);
        }
        let r = or_exit(&format!("request #{id}"), || self.job(job, ho));
        // The tier stores the cache's new whole pages (no pool: nothing
        // else runs, and the next request may take the cache).
        if let Some(t) = self.tier.as_mut()
            && let Err(e) = or_exit("the KV RAM tier", || {
                t.write(self.net, &self.cache, &self.hist)
            })
        {
            self.tier = None;
            tier::off("write-behind", &e.to_string(), Some(&*self.metrics));
        }
        self.publish_free();
        r
    }

    /// Its slot shown free (/slots, /metrics), holding the cache's rows:
    /// also before a request's last event, so that a client that has its
    /// whole response never sees the slot busy (#112).
    fn publish_free(&self) {
        self.metrics.publish_slot(
            self.slot,
            ops::SlotState {
                held: self.hist.len(),
                ..Default::default()
            },
        );
    }

    /// Run `job` alone on the engine's cache (stage S1). With `ho`, it
    /// hands over (returns its state, the cache holding its rows) when
    /// another request arrives that could share a step with it.
    fn job(&mut self, mut owned: Job, mut ho: Option<Handover>) -> Option<Seq<'a>> {
        // Out of the job while it runs alone; back in if it hands over.
        let mut constraint = owned.constraint.take();
        let job = &owned;
        let cancelled = || job.cancel.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let p = &job.prompt;
        let last = p.len() - 1;
        if debug() {
            eprintln!(
                "axon serve: #{} prefill: single-stream, {} tok",
                job.id,
                p.len()
            );
        }
        // Reuse the cached prefix; the last prompt token is always fed (its logits).
        let mut reuse = self
            .hist
            .iter()
            .zip(p)
            .take_while(|(a, b)| a == b)
            .count()
            .min(last);
        self.hist.truncate(reuse);
        // The KV RAM tier's longest stored prefix of it, copied in.
        if let Some(t) = self.tier.as_mut() {
            match t.restore(self.net, &mut self.cache, &p[..last], reuse) {
                Ok(n) => {
                    self.hist.extend_from_slice(&p[reuse..n]);
                    reuse = n;
                }
                Err(e) => {
                    // The cache's rows past `reuse` are unknown now: forget them.
                    self.tier = None;
                    tier::off("restore", &e.to_string(), Some(&*self.metrics));
                }
            }
        }
        // The backend's cancellable pieces (each at most prefill_batch;
        // on the GPU its passes, sized to the GEMM waves).
        for r in self.net.prompt_chunks(last - reuse, reuse, &self.cache) {
            let batch = &p[reuse + r.start..reuse + r.end];
            if cancelled() {
                return None;
            }
            self.net.feed_batch(batch, self.hist.len(), &mut self.cache);
            self.hist.extend_from_slice(batch);
        }
        if cancelled() {
            return None;
        }
        let logits = self.net.forward(p[last], last, &mut self.cache);
        self.hist.push(p[last]);
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut sampler = job.sample.map(Sampler::new);
        let mut source = match self.drafter.as_mut() {
            Some(d) => crate::draft::Drafter::Model(d),
            None => crate::draft::Drafter::Lookup(PromptLookup::new()),
        };
        let mut out = text_out(self.tok, job, &self.metrics);
        let mut ids = Vec::new();
        let generated = &self.generated;
        // A request that fits a slot may hand over to the batch.
        if ho
            .as_ref()
            .is_some_and(|h| h.slot_ctx.is_none_or(|c| p.len() + job.n_gen > c))
        {
            ho = None;
        }
        // Why the emit callback ended generation: a stop string, the client
        // left, or another request came that it hands over for.
        let (mut hit, mut gone, mut handed) = (false, false, false);
        let t1 = Instant::now();
        let res = generate(
            self.net,
            &mut self.cache,
            p,
            logits,
            GenOpts {
                n_gen: job.n_gen,
                stop: &job.stop_ids,
                max_draft: self.max_draft,
                sample: sampler.as_mut(),
                constraint: constraint.as_mut(),
            },
            &mut |h, max| source.draft(h, max),
            &mut |id| {
                if cancelled() {
                    gone = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                ids.push(id);
                generated.fetch_add(1, Ordering::Relaxed);
                let (content, reasoning, h) = out.push(id);
                if (!content.is_empty() || !reasoning.is_empty())
                    && job.tx.send(Event::Text { content, reasoning }).is_err()
                {
                    gone = true;
                }
                hit = h;
                if hit || gone {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                if ids.len() < job.n_gen && ho.as_mut().is_some_and(Handover::due) {
                    handed = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                Ok(())
            },
        );
        if !handed && let Some(st) = constraint.as_ref().and_then(|c| c.stall()) {
            eprintln!("axon serve: #{}: {st}", job.id);
        }
        if handed {
            // Rows 0..hist.len() - 1 are in the cache: all but the token
            // just picked, the batch's first row for it.
            // The draft model (if any) is left as it is: the batch doesn't
            // draft, and its next draft call matches its cached tokens
            // against that request's history first (draft.rs).
            let mut hist = p.clone();
            hist.extend_from_slice(&ids);
            self.hist = hist[..hist.len() - 1].to_vec();
            return Some(Seq {
                job: Job {
                    constraint,
                    ..owned
                },
                slot: 0,
                hist,
                ids,
                sampler,
                out,
                cached: reuse,
                prompt_ms,
                t1,
            });
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        // Every token but the last went through the model; the last too if
        // a stop token ended the reply (its pass picked the stop token).
        let by_stop_id = res.is_ok() && ids.len() < job.n_gen;
        let fed = ids.len() - usize::from(!by_stop_id && !ids.is_empty());
        self.hist.extend_from_slice(&ids[..fed]);
        if let Err(e) = res
            && !hit
            && !gone
        {
            self.publish_free();
            let _ = job.tx.send(Event::Error(e.to_string()));
            return None;
        }
        if gone {
            if self.log {
                eprintln!(
                    "axon serve: #{} cancelled after {} tokens",
                    job.id,
                    ids.len()
                );
            }
            return None;
        }
        let (content, reasoning) = out.finish();
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = job.tx.send(Event::Text { content, reasoning });
        }
        let finish = finish_reason(hit || by_stop_id, constraint.as_ref());
        let usage = Usage {
            prompt_tokens: p.len(),
            cached_tokens: reuse,
            completion_tokens: ids.len(),
            prompt_ms,
            decode_ms,
        };
        if self.log {
            eprintln!(
                "axon serve: #{} prompt {} tok ({} cached) in {:.1} ms, {} tok in {:.1} ms ({:.1} tok/s), {finish}",
                job.id,
                p.len(),
                reuse,
                prompt_ms,
                ids.len(),
                decode_ms,
                if decode_ms > 0.0 {
                    ids.len() as f64 * 1e3 / decode_ms
                } else {
                    0.0
                }
            );
        }
        self.publish_free();
        let _ = job.tx.send(Event::Done { usage, finish });
        None
    }
}

/// What the engine thread reports once the model is loaded.
struct Loaded {
    tok: &'static Tokenizer,
    template: Option<Template>,
    ctx: usize,
    /// The longest token's bytes: a prompt of more than `ctx` times this
    /// many bytes is more than `ctx` tokens, refused before encoding it.
    max_token_bytes: usize,
    /// Why the context is `ctx`, for a too-long prompt's error ("--ctx", or
    /// what a paged pool's pages hold and how to get more).
    ctx_why: String,
    banner: String,
    /// What decides the output bits (`crate::identity`): every response's
    /// `system_fingerprint`, GET /identity.
    identity: crate::identity::Identity,
    /// The GGUF's architecture and parameter count (ollama.rs: /api/show).
    arch: String,
    params: u64,
    /// Constrained tool calls (`Opts::constrain`): the Hermes grammars on
    /// this vocabulary, for a Qwen2.5 or Qwen3 template.
    constrain: Option<Arc<crate::constrain::Hermes>>,
    /// Constrained tool calls turned off by `--no-constrain` or
    /// AXON_CONSTRAIN=0 on a Hermes model (the identity says `no-constrain`).
    no_constrain: bool,
}

/// Load the model and serve jobs until every sender is gone. Runs on its
/// own thread: the backend never leaves it.
fn engine(
    o: EngineOpts,
    ready: mpsc::Sender<Result<Loaded, Refused>>,
    jobs: mpsc::Receiver<Job>,
    stop: Arc<AtomicBool>,
) {
    // A start that can't go on is refused through `ready` (`start` returns
    // it; `run` exits with it, code 2), never exited here: a server started
    // in a process, a test's, must not end that process (#269: a test
    // binary exited 2 with its message captured and lost).
    macro_rules! refuse {
        ($why:expr) => {{
            let _ = ready.send(Err(Refused($why)));
            return;
        }};
    }
    let (device, gpu_layers) = match crate::try_placement(o.device, o.gpu_layers) {
        Ok(p) => p,
        Err(why) => refuse!(why),
    };
    // A paged pool of a set size: tests (`Opts::kv_pages`), or
    // AXON_KV_PAGES=N (serve gates under an undersized pool; as tests',
    // refused if no paged pool fits).
    let kv_pages = match o.kv_pages {
        Some(k) => Some(k),
        None => match kv_pages_env() {
            Ok(k) => k,
            Err(why) => {
                let _ = ready.send(Err(Refused(why)));
                return;
            }
        },
    };
    // Shared prefix KV pages: `Opts::share`, else AXON_SHARE_KV, read
    // strictly before the model loads (a value other than 0, 1 or empty
    // refuses to start, #267), whether or not a paged pool comes of it.
    let share_set = match o.share {
        Some(b) => ShareSet::Opts(b),
        None => {
            let v = std::env::var_os("AXON_SHARE_KV").map(|v| v.to_string_lossy().into_owned());
            match share_env(v.as_deref()) {
                Ok(Some(b)) => ShareSet::Env(b),
                Ok(None) => ShareSet::Default,
                Err(why) => {
                    let _ = ready.send(Err(Refused(why)));
                    return;
                }
            }
        }
    };
    // Constrained tool calls: `Opts::constrain`, else AXON_CONSTRAIN, read
    // strictly, as AXON_SHARE_KV.
    let constrain_set = match o.constrain {
        Some(b) => ShareSet::Opts(b),
        None => match crate::constrain::env() {
            Ok(Some(b)) => ShareSet::Env(b),
            Ok(None) => ShareSet::Default,
            Err(why) => refuse!(why),
        },
    };
    // Closing stalled calls: `Opts::constrain_closer`, else
    // AXON_CONSTRAIN_STALL, read as strictly.
    let closer_set = match o.constrain_closer {
        Some(b) => ShareSet::Opts(b),
        None => match crate::constrain::stall_env() {
            Ok(Some(b)) => ShareSet::Env(b),
            Ok(None) => ShareSet::Default,
            Err(why) => refuse!(why),
        },
    };
    let rope = crate::rope::RopeArgs {
        ctx: o.ctx,
        ..o.rope.clone()
    };
    let model = match crate::try_open_model_with(&o.path, crate::copy_for(device), &rope) {
        Ok(m) => m,
        Err(why) => refuse!(why),
    };
    let trained = model.ctx_len() as usize;
    let yarn = crate::rope::yarn(&model).is_some();
    let fit = o.ctx.is_none();
    // The default: the trained context (the whole model on one GPU: as
    // much of it as fits, `Backend::new`'s fit); a split, a pipeline or
    // --gpu-layers keep the old cap (`SPLIT_CTX`).
    let want = match o.ctx {
        Some(n) if trained > 0 && n > trained => refuse!(format!(
            "--ctx {n} is past the {trained} tokens {} {}{}",
            o.path,
            if yarn {
                "runs with YaRN"
            } else {
                "was trained on"
            },
            if yarn {
                String::new()
            } else {
                crate::rope::ctx_hint(n, trained)
            }
        )),
        Some(n) => n,
        None if trained > 0 => trained,
        None => crate::DEFAULT_CHAT_CTX,
    };
    let split_ctx = if fit { want.min(SPLIT_CTX) } else { want };
    // The drafter's reserve (`load_pair`): a split's context if
    // --gpu-layers makes one, else at most AGENT_CTX (a 131072-token
    // reserve would take the main model's memory); it drafts up to the
    // context the main model gets, if that is shorter.
    let split = gpu_layers.is_some_and(|g| crate::hybrid::block_count(&model).is_ok_and(|n| g < n));
    let draft_ctx = match (fit, split) {
        (false, _) => want,
        (true, true) => split_ctx,
        (true, false) => want.min(AGENT_CTX),
    };
    // AXON_PAGED_KV, read once for this server.
    let paged_env = o.paged.unwrap_or_else(crate::cuda::qwen2::pages::paged_env);
    // Before the model is placed (resident experts upload GBs first): a
    // MoE model's slot pool, asked for by an explicit --parallel N > 1 and
    // budgeted by its placement (pages first, then the resident experts).
    let moe = crate::model::is_moe(&model).then_some(model.arch.as_str());
    // Several --gpus / AXON_GPUS: a pipeline (an unreadable list is the
    // load's refusal, below).
    let one_gpu = !matches!(crate::lm::gpus_setting(), Ok(Some(l)) if l.len() > 1);
    let refusal = pool_refusal(moe, o.parallel, o.parallel_set, device, paged_env, one_gpu);
    if let Some(why) = refusal {
        refuse!(why);
    }
    let ask = pool_ask(
        moe,
        o.parallel,
        o.parallel_set,
        device,
        paged_env,
        one_gpu,
        kv_pages,
    );
    let tok: &'static Tokenizer = Box::leak(Box::new(Tokenizer::from_gguf(&model)));
    let dm = match o.draft_model.as_ref().filter(|_| o.max_draft > 0) {
        None => None,
        Some(p) => {
            let opened = crate::pull::resolve(p).and_then(|path| {
                crate::draft::DraftModel::open(&path, crate::copy_for(device), &model, tok)
                    .map_err(|e| format!("--draft-model {e}"))
            });
            match opened {
                Ok(d) => Some(d),
                Err(why) => refuse!(why),
            }
        }
    };
    // The Q6_K prefill copy waits for the cache and slots (below).
    let place = crate::lm::Placing {
        split_ctx,
        defer_q6k8: true,
        paged: paged_serve(device, o.parallel, paged_env),
        gpu_experts: o.gpu_experts,
        pool: ask,
        numerics: o.numerics,
    };
    let loaded = crate::try_backend_and_drafter(
        &model,
        dm.as_ref(),
        device,
        want,
        gpu_layers,
        o.kv,
        fit,
        place,
        draft_ctx,
    );
    let (mut net, drafter) = match loaded {
        Ok(l) => l,
        Err(why) => refuse!(why),
    };
    let ctx = net.ctx(want);
    let why = match &net.0 {
        _ if ctx >= want => None,
        Inner::Cuda(_) => Some(gpu_fit_note(ctx, want, o.kv, gpu_layers.is_some())),
        Inner::Pipeline(_) => Some(format!(
            "{ctx} fit on the GPUs beside the weights, of the model's {want} \
             (--ctx N for another{})",
            if o.kv == KvType::Q8 {
                ""
            } else {
                "; --kv q8 halves the KV cache"
            }
        )),
        Inner::Hybrid(_) => Some(format!(
            "the default for a CPU/GPU split (automatic or --gpu-layers): a cache for the \
             model's {want} tokens would take GPU memory from its layers \
             (--ctx N for another)"
        )),
        Inner::Moe(_) => Some(format!(
            "{ctx} fit on the GPU beside the attention weights, of the model's {want} \
             (--ctx N for another)"
        )),
        Inner::Cpu(_) => None,
    };
    let (ctx, why) = match &net.0 {
        Inner::Cpu(n) if fit => {
            let elem = if crate::kv::use_f32() { 4 } else { 2 };
            let per_pos = (n.n_layers * 2 * n.n_kv_heads * n.head_dim * elem) as u64;
            // A mapped model's pages must stay in memory too.
            let mapped = match model.file_backed() {
                true => std::fs::metadata(&o.path).map_or(0, |m| m.len()),
                false => 0,
            };
            cpu_ctx(want, per_pos, mapped, crate::gguf::mem_available())
        }
        _ => (ctx, why),
    };
    // (A paged pool plans its own context: below. A MoE pool's context is
    // the placement's, said here.)
    if let Some(why) =
        why.filter(|_| o.log && (ask.is_some() || !paged_serve(device, o.parallel, paged_env)))
    {
        eprintln!("axon serve: context {ctx} tokens: {why}");
    }
    let template = Template::new(tok, &model);
    let kvs = match &net.0 {
        Inner::Cuda(n) => format!("cuda, kv {}", n.kv_name()),
        Inner::Hybrid(n) => format!("{}, kv {}", n.describe(ctx), n.kv_name()),
        Inner::Pipeline(n) => format!("{}, kv {}", n.describe(ctx), n.kv_name()),
        Inner::Moe(n) => format!("{}, kv {}", n.describe(ctx), n.kv_name()),
        Inner::Cpu(_) => "cpu".into(),
    };
    let drafts = dm.as_ref().map_or(String::new(), |d| {
        format!(", draft model {} K={}", d.name(), o.max_draft)
    });
    // Continuous batching runs on one GPU holding every layer, or a
    // qwen3moe / gpt-oss with its attention there (its pool budgeted by its
    // placement, `ask`): the CPU, a CPU/GPU split and a multi-GPU pipeline
    // (AXON_GPUS) serve one request at a time, and an explicit --parallel N
    // there is refused.
    let batches = match &net.0 {
        Inner::Cuda(_) => true,
        Inner::Moe(n) => ask.is_some() && n.poolable().is_ok(),
        _ => false,
    };
    if o.parallel > 1 && o.parallel_set && !batches {
        refuse!(format!(
            "--parallel {}: batching many requests needs the whole model on one GPU \
             (--device cuda; not with --gpu-layers or several AXON_GPUS); this backend \
             serves one request at a time (--parallel 1)",
            o.parallel
        ));
    }
    // The slots and their context (`plan_slots`), measured against the GPU
    // memory free now: a pool of N slots is N caches (the single-request
    // path runs in a slot, with scratch of its own: `serve_bytes_kv`).
    let kv = match o.kv {
        KvType::Q8 => CacheKv::Q8 { group: 0 },
        _ => CacheKv::F16,
    };
    // Paged KV (specs r11): a slot is a cap, the pool a page budget.
    let mut paged_miss: Option<String> = None;
    let paged = match &net.0 {
        Inner::Cuda(n) if paged_serve(device, o.parallel, paged_env) => {
            let slots = if o.parallel_set {
                o.parallel
            } else {
                PAGED_PARALLEL
            };
            let free = n.free_bytes().ok().map(|f| f as usize);
            let plan = free.and_then(|free| paged_plan(n, kv, want.max(ctx), slots, free, !fit));
            // Why not: in the refusal below, or, if the server starts with
            // reserved slots instead, said then (also under --quiet).
            if plan.is_none() {
                let why = match fit {
                    false => format!(
                        "KV pages for one {ctx}-token sequence (--ctx) don't fit beside the \
                         model and the scratch of {slots} slots"
                    ),
                    true => format!(
                        "not even 1024 tokens of KV pages fit beside the model and the scratch \
                         of {slots} slots"
                    ),
                };
                // The figure only when it could be read.
                let why = match free {
                    Some(f) => format!("{why} ({:.2} GiB of GPU memory free)", f as f64 / GIB),
                    None => why,
                };
                paged_miss = Some(why);
            }
            // Tests, AXON_KV_PAGES: fewer pages (the cap within them).
            plan.map(|p| match kv_pages {
                Some(k) => cap_pages(p, k),
                None => p,
            })
        }
        // A MoE model's pool (M3a), budgeted by its placement (`ask`). It
        // is paged only, so there are no reserved slots to fall back to:
        // an explicit --parallel N (the only way to ask) that doesn't fit
        // is refused here.
        Inner::Moe(n) => match ask {
            Some(a) => {
                let free = n.gpu_net().free_bytes().ok().map(|f| f as usize);
                let plan = free.and_then(|free| moe_paged_plan(n, kv, ctx, a, free, !fit));
                if plan.is_none() {
                    refuse!(format!(
                        "--parallel {}: the slot pool ({} KV pages, {} tokens, and the scratch \
                         of {} slots) doesn't fit beside the model{}; a smaller --ctx, --kv q8, \
                         fewer --parallel or --gpu-experts, or --parallel 1",
                        o.parallel,
                        a.pages_at(ctx),
                        a.pages_at(ctx).saturating_mul(PAGE_TOKENS),
                        a.slots,
                        free.map_or(String::new(), |f| format!(
                            " ({:.2} GiB of GPU memory free)",
                            f as f64 / GIB
                        ))
                    ));
                }
                plan
            }
            None => None,
        },
        _ => None,
    };
    let plan = match &net.0 {
        // A MoE pool's pages are its ask (one context's by default), not
        // what fits: said when they hold less than the context it was
        // placed for (AXON_KV_PAGES, or less memory than the placement
        // measured), or are fewer than asked (an AXON_KV_PAGES past what
        // fits: the placement's probe of those pages then failed too, so
        // no experts are resident, as the banner says); a context shorter
        // than the model's is said as without a pool (`why`, above).
        Inner::Moe(_) if paged.is_some() => {
            let p = paged.as_ref().expect("paged");
            let asked = ask.map_or(p.pages, |a| a.pages_at(ctx));
            let fewer = match p.pages < asked {
                true => format!("; {asked} were asked, {} fit", p.pages),
                false => String::new(),
            };
            let note = match (p.cap < ctx, p.pages < asked) {
                (true, _) => Some(format!(
                    "context {} tokens: the slot pool's {} KV pages hold {} tokens, of the \
                     {ctx} the model was placed for (AXON_KV_PAGES sets the pages){fewer}",
                    p.cap,
                    p.pages,
                    p.pages * PAGE_TOKENS
                )),
                (false, true) => Some(format!(
                    "the slot pool has {} KV pages, fewer than the {asked} asked \
                     (AXON_KV_PAGES): what fits beside the model",
                    p.pages
                )),
                (false, false) => None,
            };
            SlotPlan {
                slots: p.slots,
                ctx: p.cap,
                note,
            }
        }
        _ if paged.is_some() => {
            let p = paged.as_ref().expect("paged");
            SlotPlan {
                slots: p.slots,
                ctx: p.cap,
                note: (p.cap < want).then(|| {
                    format!(
                        "context {} tokens: the KV pages that fit in GPU memory hold {} tokens, \
                         of the model's {want}{}",
                        p.cap,
                        p.pages * PAGE_TOKENS,
                        if kv == CacheKv::F16 {
                            " (--kv q8 holds twice as many)"
                        } else {
                            ""
                        }
                    )
                }),
            }
        }
        Inner::Cuda(n) if o.parallel > 1 => match n.free_bytes() {
            Ok(free) => {
                let free = free as usize;
                let fits = |kv, s, c| n.serve_bytes_kv(kv, s, c).saturating_add(POOL_SPARE) <= free;
                let mut p =
                    plan_slots(ctx, !fit, o.parallel, o.parallel_set, |s, c| fits(kv, s, c));
                // The q8 cache's slots at this context, for the note.
                if p.slots == 1 && kv == CacheKv::F16 && !o.parallel_set {
                    let q8 = CacheKv::Q8 { group: 0 };
                    let s8 = (2..=o.parallel).rev().find(|&s| fits(q8, s, ctx));
                    if let (Some(s8), Some(note)) = (s8, p.note.as_mut()) {
                        note.push_str(&format!("; --kv q8: {s8} at {ctx}"));
                    }
                }
                p
            }
            Err(e) => SlotPlan::one(ctx, Some(e)),
        },
        _ => SlotPlan::one(ctx, None),
    };
    // An explicit --parallel N (or a test's paged pool) that doesn't fit is
    // refused, not quietly served with fewer slots (#137); --parallel left
    // out keeps the automatic sizing, and falling back to one request at a
    // time is said even under --quiet.
    let vram = || match &net.0 {
        Inner::Cuda(n) => n.free_bytes().ok().map(|f| {
            (
                n.serve_bytes_kv(kv, o.parallel, plan.ctx)
                    .saturating_add(POOL_SPARE),
                f as usize,
            )
        }),
        _ => None,
    };
    if let Some(why) = parallel_refusal(
        Asked {
            parallel: o.parallel,
            parallel_set: o.parallel_set,
            paged: kv_pages.is_some(),
        },
        &plan,
        paged.is_some(),
        paged_miss.as_deref(),
        vram,
    ) {
        let _ = ready.send(Err(Refused(why)));
        return;
    }
    if let Some(why) = &paged_miss {
        eprintln!("axon serve: no paged KV pool: {why}; slots reserved whole instead");
    }
    // Said even under --quiet: one request at a time, or the context an
    // explicit --parallel N got (shorter than asked for: its other axis).
    let one = o.parallel > 1 && plan.slots < 2;
    if let Some(note) = (plan.note.as_ref()).filter(|_| o.log || one || o.parallel_set) {
        eprintln!("axon serve: {note}");
    }
    // With a pool, the context served is a slot's (every request fits
    // one), and the single-request cache is a view of a slot's rows
    // (`slot_cache`, pointed at a slot per request: `Batch::lend_solo`),
    // so no cache beside the pool and a hand-over copies nothing).
    let ctx = plan.ctx;
    let mut pool = match plan.slots {
        0 | 1 => None,
        n => {
            // Tests shrink the slots below the context (`Opts::slot_ctx`).
            let slot_ctx = o.slot_ctx.map_or(ctx, |c| c.min(ctx));
            let made = match &paged {
                Some(p) => net.new_pool_paged(n, slot_ctx, p.pages),
                None => net.new_pool(n, slot_ctx),
            };
            match made {
                Ok(pool) => Some((pool, n, slot_ctx)),
                Err(why) if o.parallel_set => {
                    let _ = ready.send(Err(Refused(format!(
                        "--parallel {}: the {n}-slot pool couldn't be made ({why}); fewer \
                         --parallel, a smaller --ctx or --kv q8",
                        o.parallel
                    ))));
                    return;
                }
                Err(why) => {
                    eprintln!("axon serve: one request at a time ({why})");
                    None
                }
            }
        }
    };
    let solo = pool.as_ref().map(|(p, _, _)| net.slot_cache(p, 0));
    let cache = match solo {
        Some(Ok(c)) => c,
        Some(Err(why)) if o.parallel_set => {
            let _ = ready.send(Err(Refused(format!(
                "--parallel {}: the slot pool's request view couldn't be made ({why}); fewer \
                 --parallel, a smaller --ctx or --kv q8",
                o.parallel
            ))));
            return;
        }
        Some(Err(why)) => {
            eprintln!("axon serve: one request at a time ({why})");
            pool = None;
            net.new_cache(ctx)
        }
        None => net.new_cache(ctx),
    };
    // The Q6_K prefill copy only out of what the cache and slots leave
    // (prefill-only: the same products without it, slower).
    if let Inner::Cuda(n) = &mut net.0 {
        match n.make_q6k8_spare() {
            Ok(Some(false)) if o.log => eprintln!(
                "axon serve: no Q6_K prefill copy ({:.2} GiB free beside the caches; it \
                 speeds up prefill): a smaller --ctx or --parallel, or --kv q8, makes room",
                n.free_bytes().unwrap_or(0) as f64 / GIB
            ),
            Err(e) => eprintln!("axon serve: no Q6_K prefill copy: {e}"),
            _ => {}
        }
    }
    let net = net;
    let mut e = Engine {
        net: &net,
        tok,
        cache,
        hist: Vec::new(),
        max_draft: o.max_draft,
        drafter,
        log: o.log,
        generated: o.generated,
        metrics: o.metrics.clone(),
        slot: 0,
        tier: None,
    };
    let mut batch = pool.map(|(pool, n, slot_ctx)| {
        let policy = engine::ChunkPolicy {
            floor: o.prefill_chunk,
            step_ms: o.step_ms,
            step_tokens: o.sched.step_tokens,
            legacy: o.sched.legacy,
        };
        let mut b = Batch::new(
            &net,
            pool,
            n,
            slot_ctx,
            policy,
            o.sched,
            o.log,
            e.generated.clone(),
        );
        if let Some(g) = o.kv_grow {
            b.set_grow_tokens(g);
        }
        b.metrics = Some(o.metrics.clone());
        // Shared prefixes (a paged pool's; on by default, off under fast
        // kernels): the start line says which and why. Under --quiet too
        // when AXON_SHARE_KV set it or fast kernels turned the default off.
        let fast = net.fast_kernels();
        // A MoE pool (M3a) doesn't share yet (its tests are M3b's), whatever
        // asked: said under --quiet too when AXON_SHARE_KV=1 did.
        if let Inner::Moe(_) = &net.0 {
            b.set_share(false);
            SHARING.store(false, Ordering::Relaxed);
            if o.log || share_set == ShareSet::Env(true) {
                eprintln!("axon serve: {}", moe_share_line(share_set));
            }
            return b;
        }
        let on = b.set_share(share_on(share_set.value(), fast));
        SHARING.store(on, Ordering::Relaxed);
        if (o.log || share_said(share_set, fast)) && b.pages().is_some() {
            eprintln!("axon serve: {}", share_line(share_set, fast));
        }
        b
    });
    // What decides the output bits, before the KV RAM tier's allocator
    // thread starts pinning: it is the last driver and file work before the
    // server says ready, and with the thread pinning beside it start-up took
    // 2-6 s instead of 2 (MEASURED 1027-134559-a975, 20G; the suspect, not
    // proven). The identity doesn't depend on the tier.
    let identity = crate::identity::of(&o.path, &model, &net);
    // The KV RAM tier (`--cache-ram`, default off): sized against the RAM
    // available now (the model loaded), and what bounds it (auto is off
    // under a binding cgroup limit). On the GPU the whole size is
    // page-locked from here on, by a thread (or before the server answers,
    // with AXON_KV_RAM_ALLOC=start), used or not; a CPU's pages are
    // ordinary memory, taken as pages are stored.
    let avail = crate::gguf::mem::avail();
    let ram = match o.cache_ram.bytes(avail.as_ref()) {
        Ok(n) => n,
        Err(why) => {
            let _ = ready.send(Err(Refused(why)));
            return;
        }
    };
    let tier_note = match ram {
        0 if o.cache_ram == tier::CacheRam::Auto => Some(format!(
            ", KV RAM tier off (--cache-ram auto: {})",
            tier::CacheRam::auto_off(avail.as_ref()).unwrap_or_else(|| "under a page".into())
        )),
        0 => None,
        n => {
            let on = match batch.as_mut() {
                Some(b) => match b.set_cache_ram(n, o.cache_ram_alloc) {
                    Ok(on) => on,
                    Err(why) => {
                        let _ = ready
                            .send(Err(Refused(format!("--cache-ram {}: {why}", tier::gib(n)))));
                        return;
                    }
                },
                None => {
                    e.tier = tier::CacheTier::new(&net, &e.cache, n, Some(o.metrics.clone()));
                    e.tier
                        .as_ref()
                        .map(|t| (t.t.store.cap(), "host memory".into()))
                }
            };
            Some(match on {
                Some((cap, how)) => format!(
                    ", KV RAM tier {}{} ({how})",
                    tier::gib(cap as u64),
                    if o.cache_ram == tier::CacheRam::Auto {
                        " (--cache-ram auto)"
                    } else {
                        ""
                    }
                ),
                None => ", KV RAM tier off (no KV page image on this backend)".to_string(),
            })
        }
    };
    let served = batch.as_ref().map_or(ctx, |b| b.ctx.min(ctx));
    let moe_net = match &net.0 {
        Inner::Moe(n) => Some(n),
        _ => None,
    };
    let banner = match (&batch, &paged, moe_net) {
        // A MoE pool (M3a): `kvs` says where the experts are (how many
        // layers resident); the pages are the placement's ask.
        (Some(b), Some(p), Some(n)) => format!(
            "{kvs}, ctx {served}{drafts}, {} slots over {} KV pages x {PAGE_TOKENS} = {} tokens \
             ({:.2} GiB; {} sequences of the full {served} at once, cap {served})",
            b.slots,
            p.pages,
            p.pages * PAGE_TOKENS,
            (p.pages * n.gpu_net().page_bytes(kv)) as f64 / GIB,
            p.pages / served.div_ceil(PAGE_TOKENS).max(1),
        ),
        (Some(b), Some(p), None) => format!(
            "{kvs}, ctx {served}{drafts}, every layer on the GPU, KV: {} pages x {PAGE_TOKENS} = \
             {} tokens ({} sequences of the full {served} at once) over up to {} slots \
             (cap {served})",
            p.pages,
            p.pages * PAGE_TOKENS,
            p.pages / served.div_ceil(PAGE_TOKENS).max(1),
            b.slots
        ),
        (Some(b), None, _) => {
            format!("{kvs}, ctx {served}{drafts}, {} requests at once", b.slots)
        }
        (None, _, _) => format!("{kvs}, ctx {ctx}{drafts}, one request at a time"),
    };
    // Constrained tool calls (`Opts::constrain`, on by default): the Hermes
    // grammars on this vocabulary (its trie: ~0.1 s at 152k tokens, here;
    // a grammar per set of tool names, on a request's thread). On, the
    // banner names it. Off by the switch: a line says so (AXON_CONSTRAIN=0
    // even under --quiet). Refused: a line says why, even under --quiet
    // when AXON_CONSTRAIN=1 asked for it (an operator who set it must be
    // able to tell it's off), and not for a template whose calls aren't
    // Hermes (the default holds Hermes calls only).
    let hermes_family = matches!(
        template.as_ref().map(tools::family),
        Some(Some(tools::Family::Qwen25 | tools::Family::Qwen3))
    );
    let constrain = match constrain_set.value() {
        Some(false) => {
            if o.log || matches!(constrain_set, ShareSet::Env(_)) {
                eprintln!(
                    "axon serve: constrained tool calls off ({})",
                    match constrain_set {
                        ShareSet::Env(_) => "AXON_CONSTRAIN=0",
                        _ => "--no-constrain",
                    }
                );
            }
            None
        }
        _ => {
            let h = match template.as_ref().map(tools::family) {
                Some(Some(tools::Family::Qwen25 | tools::Family::Qwen3)) => {
                    let v = Arc::new(crate::constrain::Vocab::new(tok, net.vocab()));
                    // Off: a line says so, as the kill switch's does.
                    let stall = match closer_set.value() {
                        Some(false) => {
                            eprintln!(
                                "axon serve: stalled tool calls aren't cut off ({}): a held \
                                 call in a loop runs to max_tokens",
                                match closer_set {
                                    ShareSet::Env(_) => "AXON_CONSTRAIN_STALL=0",
                                    _ => "Opts::constrain_closer",
                                }
                            );
                            None
                        }
                        _ => Some(
                            o.constrain_stall
                                .unwrap_or(crate::constrain::Stall::DEFAULT),
                        ),
                    };
                    crate::constrain::Hermes::new(v, o.metrics.constrain.clone(), stall)
                        .map(Arc::new)
                }
                Some(Some(f)) => Err(format!(
                    "the chat template's tool calls are {}; this release holds Hermes calls \
                     (Qwen2.5, Qwen3) only",
                    match f {
                        tools::Family::Llama31 => "Llama 3.1's",
                        tools::Family::Harmony => "gpt-oss's (Harmony)",
                        tools::Family::Qwen25 | tools::Family::Qwen3 => unreachable!(),
                    }
                )),
                Some(None) => Err("the chat template has no tool-call format".into()),
                None => Err("the model has no chat template".into()),
            };
            h.map_err(|why| {
                let asked = matches!(constrain_set, ShareSet::Env(true));
                if asked || (o.log && hermes_family) {
                    let by = if asked { " (AXON_CONSTRAIN=1)" } else { "" };
                    eprintln!("axon serve: constrained tool calls{by} off: {why}")
                }
            })
            .ok()
        }
    };
    let banner = banner
        + tier_note.as_deref().unwrap_or("")
        + &(constrain.as_ref())
            .map(|g| format!(", constrained tool calls ({})", g.field()))
            .unwrap_or_default();
    // The pool's slots and pages in /slots (and /metrics) before `start`
    // returns. The loop below publishes on every turn, but its first turn
    // came after `ready`: a /slots right after `start` saw the default (one
    // slot, no pages) whenever this thread lost the CPU in between (#292's
    // full-rel 0fb5, `serve_moe_pool_before_experts` under 6 test threads).
    if let Some(b) = &batch {
        b.publish();
    }
    if ready
        .send(Ok(Loaded {
            tok,
            template,
            ctx: served,
            max_token_bytes: tok.max_token_bytes(),
            ctx_why: match &paged {
                Some(p) if batch.is_some() && served < want => format!(
                    "the KV pages that fit in GPU memory beside the model hold {} tokens: \
                     send a shorter prompt, or start the server with {}a smaller model or \
                     less else on the GPU",
                    p.pages * PAGE_TOKENS,
                    if kv == CacheKv::F16 { "--kv q8, " } else { "" }
                ),
                _ => "--ctx".into(),
            },
            banner,
            identity,
            arch: model.arch.clone(),
            params: model.total_params(),
            constrain,
            // Only where it changes tokens: a model whose calls the default
            // holds (a Llama or gpt-oss server's identity doesn't move).
            no_constrain: constrain_set.value() == Some(false) && hermes_family,
        }))
        .is_err()
    {
        return;
    }
    // The first statement after the send: nothing that publishes may go
    // between them, `serve_slots_at_start` (which reads in this hold)
    // couldn't tell a publish there from one before `ready`.
    if let Some(d) = o.ready_hold {
        std::thread::sleep(d);
    }
    let mut waiting: VecDeque<Job> = VecDeque::new();
    loop {
        if let Some(b) = batch.as_mut() {
            b.poll_tier();
            b.publish();
        }
        if batch.as_ref().is_none_or(Batch::idle) && waiting.is_empty() {
            // #170: an idle batch's backlog goes to the KV RAM tier a piece
            // at a time, and a new request waits for one piece at most.
            if let Some(b) = batch.as_mut().filter(|b| b.backlog()) {
                // Tests: smaller pieces, and what the loop did (#170).
                #[cfg(test)]
                let piece = e.metrics.tier_faults.idle_bytes();
                #[cfg(not(test))]
                let piece = tier::IDLE_BYTES;
                b.flush_idle(piece);
                #[cfg(test)]
                e.metrics.tier_faults.piece(&e.metrics);
                match jobs.try_recv() {
                    Ok(job) => {
                        #[cfg(test)]
                        e.metrics.tier_faults.job();
                        waiting.push_back(job);
                    }
                    Err(mpsc::TryRecvError::Empty) if !stop.load(Ordering::Relaxed) => continue,
                    Err(_) => return,
                }
            } else {
                // Tests: nothing to do, a request's tail included (#172).
                #[cfg(test)]
                e.metrics.tier_faults.idle();
                match jobs.recv_timeout(Duration::from_millis(100)) {
                    Ok(job) => {
                        #[cfg(test)]
                        e.metrics.tier_faults.job();
                        waiting.push_back(job);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) if !stop.load(Ordering::Relaxed) => {
                        continue;
                    }
                    Err(_) => return,
                }
            }
        }
        let Some(b) = batch.as_mut() else {
            if let Some(job) = waiting.pop_front() {
                e.run(job, None);
            }
            continue;
        };
        waiting.retain(|j| !j.cancel.load(Ordering::Relaxed));
        let sched = b.sched;
        let admitted = match sched.order {
            engine::AdmitOrder::Fifo => {
                // Take requests off the channel only as far as slots can
                // start them (and a few that can't, which wait to run
                // alone): the bounded channel stays the queue (full: a 503).
                loop {
                    let fit = waiting.iter().filter(|j| fits_slot(j, b.ctx)).count();
                    if fit > b.free() || waiting.len() > b.slots {
                        break;
                    }
                    match jobs.try_recv() {
                        Ok(job) => waiting.push_back(job),
                        Err(_) => break,
                    }
                }
                // Admit the first request that fits a slot (its prompt then
                // fed a chunk per step) if others run or wait; one alone runs
                // the S1 way, as does one that fits no slot, once the batch
                // is idle.
                let first_fit = waiting.iter().position(|j| fits_slot(j, b.ctx));
                if let Some(i) = first_fit
                    && b.can_admit(&waiting[i])
                    && (!b.idle() || waiting.len() > 1)
                {
                    let job = waiting.remove(i).unwrap();
                    let out = text_out(e.tok, &job, &e.metrics);
                    let tx = job.tx.clone();
                    if let Err(err) = or_exit("an admission", || b.admit(job, out)) {
                        fatal(b, &err, Some(tx));
                    }
                    1
                } else {
                    0
                }
            }
            engine::AdmitOrder::Sjf => {
                // Shortest first needs to see the queue: take requests off
                // the channel up to max(slots, 16) held here (the channel,
                // `--max-queue`, still bounds the rest: a 503 past
                // max_queue + that many).
                while waiting.len() < b.slots.max(16) {
                    match jobs.try_recv() {
                        Ok(job) => waiting.push_back(job),
                        Err(_) => break,
                    }
                }
                let mut n = 0;
                // After a refusal for pages only short prompts go on (fed in
                // a step, they don't hold up the refused one long), until it
                // has waited twice the age bound: then it ends the round, so
                // nothing takes the pages it waits for (its wait is bounded).
                let mut paged_out = false;
                for id in admit_order(b, &waiting, sched.age_ms) {
                    let i = waiting.iter().position(|j| j.id == id).expect("waiting");
                    // One alone (nothing runs, nothing else waits) runs the
                    // S1 way.
                    if b.idle() && waiting.len() < 2 {
                        break;
                    }
                    if paged_out && !b.is_short(&waiting[i]) {
                        continue;
                    }
                    match b.admit_check(&waiting[i]) {
                        engine::Admit::Yes => {}
                        // Its class (long: lanes; short: two steps' worth)
                        // is full: the other class may still start.
                        engine::Admit::Lane => continue,
                        // No slot: nobody else starts either.
                        engine::Admit::Slot => break,
                        engine::Admit::Pages => {
                            let age = waiting[i].arrived.elapsed().as_millis() as u64;
                            if pages_block(age, sched.age_ms) {
                                break;
                            }
                            paged_out = true;
                            continue;
                        }
                    }
                    let job = waiting.remove(i).unwrap();
                    let out = text_out(e.tok, &job, &e.metrics);
                    let tx = job.tx.clone();
                    if let Err(err) = or_exit("an admission", || b.admit(job, out)) {
                        fatal(b, &err, Some(tx));
                    }
                    n += 1;
                }
                n
            }
        };
        publish_waiting(&e.metrics, &waiting);
        if admitted == 0 && b.idle() {
            if let Some(job) = waiting.pop_front() {
                // Not waiting any more: `Engine::run` publishes the list
                // without it (#268: else an idle server showed it waiting
                // until the next request).
                let ho = Handover {
                    jobs: &jobs,
                    waiting: &mut waiting,
                    slot_ctx: Some(b.ctx),
                    room: b.slots,
                    metrics: e.metrics.clone(),
                };
                // It runs in a slot (the engine's cache is a view of it,
                // pointed at the one with its longest prefix, else the
                // least recently used): from the rows the slot holds, and
                // the slot holds its rows after.
                let lent = or_exit("a slot for a request alone", || {
                    b.lend_solo(&job.prompt, job.n_gen, &mut e.cache)
                });
                match lent {
                    Ok(hist) => e.hist = hist,
                    Err(err) => fatal(b, &err, Some(job.tx.clone())),
                }
                e.slot = b.solo_slot();
                match e.run(job, Some(ho)) {
                    Some(seq) => {
                        let tx = seq.job.tx.clone();
                        if let Err(err) = or_exit("a hand-over", || b.adopt(seq, &mut e.cache)) {
                            fatal(b, &err, Some(tx));
                        }
                    }
                    None => {
                        if let Err(err) = b.end_solo(std::mem::take(&mut e.hist), &mut e.cache) {
                            fatal(b, &err, None);
                        }
                    }
                }
            }
            continue;
        }
        if let Err(err) = or_exit("a batched step", || b.step()) {
            fatal(b, &err, None);
        }
    }
}

/// The engine's waiting list, for GET /slots (`Metrics::publish_waiting`).
fn publish_waiting(m: &ops::Metrics, waiting: &VecDeque<Job>) {
    let w = waiting.iter().map(|j| (j.id, j.prompt.len(), j.arrived));
    m.publish_waiting(w.collect());
}

/// Whether a request refused for pages, waiting `age` ms, ends the
/// admission round (nobody else starts this iteration): once it has
/// waited twice the age bound (`bound` > 0). Before that, short prompts
/// that fit the pages left may still start.
fn pages_block(age: u64, bound: u64) -> bool {
    bound > 0 && age >= 2 * bound
}

/// The ids of the waiting requests that fit a slot, in admission order
/// (`engine::admit_key`: aged ones first, then the shortest uncached
/// prompt, then arrival). The uncached length (a walk over every free
/// slot's prefix, `Batch::uncached`) is taken for the 2 x lanes shortest
/// prompts only; the rest are keyed on their length (128 waiting x 128
/// slots of walks per iteration otherwise).
fn admit_order(b: &Batch, waiting: &VecDeque<Job>, age_ms: u64) -> Vec<u64> {
    let now = Instant::now();
    let mut fits: Vec<&Job> = waiting.iter().filter(|j| fits_slot(j, b.ctx)).collect();
    fits.sort_by_key(|j| (j.prompt.len(), j.id));
    let probe = 2 * b.lanes();
    let mut keys: Vec<_> = (fits.iter().enumerate())
        .map(|(r, j)| {
            let age = now.saturating_duration_since(j.arrived).as_millis() as u64;
            let len = j.prompt.len().saturating_sub(1);
            let aged = age_ms > 0 && age >= age_ms;
            let un = match r < probe && !aged {
                true => b.uncached(j).unwrap_or(len),
                false => len,
            };
            (engine::admit_key(un, age, age_ms, j.id), j.id)
        })
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, id)| id).collect()
}

/// A device error in the batch: every request in it (and `tx`'s) gets it,
/// then the process exits (CUDA errors are sticky; see `or_exit`).
fn fatal(b: &mut Batch, err: &str, tx: Option<mpsc::Sender<Event>>) -> ! {
    eprintln!(
        "axon serve: the engine failed: {err}; exiting{}",
        share_hint()
    );
    b.fail_all(err);
    if let Some(tx) = tx {
        let _ = tx.send(Event::Error(err.to_string()));
    }
    std::process::exit(70);
}

/// The default context where the trained one isn't served: a CPU/GPU
/// split, a multi-GPU pipeline, --gpu-layers (a long cache there costs GPU
/// layers or the fit; `Backend::new_capped`).
const SPLIT_CTX: usize = crate::DEFAULT_CHAT_CTX;

/// The shortest slot the default trades context for: agent harnesses send
/// 10k-40k-token prompts, so below min(context, this) one request at a
/// time with the whole context wins over batching (`plan_slots`).
pub const AGENT_CTX: usize = 32768;

/// VRAM a pool leaves free beyond itself and the single-request path's
/// scratch (transient buffers).
const POOL_SPARE: usize = 256 << 20;

/// Most requests at once with paged KV when --parallel isn't given: a
/// slot costs a table row and its scratch, its KV only what it holds.
pub(crate) const PAGED_PARALLEL: usize = 16;

/// Positions per KV page (cuda qwen2 pages.rs).
const PAGE_TOKENS: usize = 64;

/// Why a mixture-of-experts model (`moe`: its architecture) can't have the
/// slot pool an explicit --parallel N > 1 asks for (M3a): deepseek2 has
/// none (its MLA layers have no paged or multi-sequence pass: M9b), and
/// qwen3moe's and gpt-oss's is on one GPU (`device`; `one_gpu`: not
/// several --gpus / AXON_GPUS) and paged only (`paged`: AXON_PAGED_KV).
/// Asked before the placement (resident experts upload GBs first, #127
/// review). The default --parallel never asks: a MoE model then serves one
/// request at a time on main's path (one cache, its experts placed after
/// it); M3b makes the pool its default.
fn pool_refusal(
    moe: Option<&str>,
    parallel: usize,
    parallel_set: bool,
    device: Device,
    paged: bool,
    one_gpu: bool,
) -> Option<String> {
    let arch = moe.filter(|_| parallel > 1 && parallel_set)?;
    match (arch, device, paged) {
        ("deepseek2", _, _) => Some(format!(
            "--parallel {parallel}: deepseek2 serves one request at a time (its MLA \
             attention has no slot pool yet): --parallel 1"
        )),
        (_, Device::Cuda, _) if !one_gpu => Some(format!(
            "--parallel {parallel}: a mixture-of-experts model batches requests on one GPU \
             only (--gpus / AXON_GPUS lists several): one GPU, or --parallel 1"
        )),
        (_, Device::Cuda, true) => None,
        (_, Device::Cuda, false) => Some(format!(
            "--parallel {parallel}: a mixture-of-experts model batches requests on paged KV \
             only (AXON_PAGED_KV=0 turns it off): unset AXON_PAGED_KV, or --parallel 1"
        )),
        _ => Some(format!(
            "--parallel {parallel}: a mixture-of-experts model batches requests on the GPU \
             only (--device cuda); on the CPU it serves one request at a time (--parallel 1)"
        )),
    }
}

/// The slot pool a MoE model's placement budgets (`lm::Placing::pool`):
/// `parallel` slots over `kv_pages` pages (None: one context's,
/// `PoolAsk::pages_at`) when `pool_refusal` lets an explicit --parallel N
/// (N > 1) through on a MoE model (qwen3moe or gpt-oss: it refuses
/// deepseek2). None otherwise: a dense model's pool is planned after its
/// placement (`paged_plan`), and a MoE model without --parallel N serves
/// one request at a time.
fn pool_ask(
    moe: Option<&str>,
    parallel: usize,
    parallel_set: bool,
    device: Device,
    paged: bool,
    one_gpu: bool,
    kv_pages: Option<usize>,
) -> Option<crate::lm::PoolAsk> {
    moe.filter(|_| parallel > 1 && parallel_set)?;
    let refused = pool_refusal(moe, parallel, parallel_set, device, paged, one_gpu);
    refused.is_none().then_some(crate::lm::PoolAsk {
        slots: parallel,
        pages: kv_pages,
    })
}

/// What the server was asked for (`parallel_refusal`): --parallel and
/// whether it was given, and a paged pool of a set size (`Opts::kv_pages`,
/// tests only).
#[derive(Clone, Copy)]
struct Asked {
    parallel: usize,
    parallel_set: bool,
    paged: bool,
}

/// Why the server must not start with `plan` (#137): --parallel N given
/// and fewer than N slots fit, or a paged pool asked for and none fits.
/// `paged_miss`: why the paged pool didn't fit, when it was tried (then the
/// slots are reserved whole, and those didn't fit either). `vram`: the bytes
/// N reserved slots at the plan's context need (with POOL_SPARE) and the
/// bytes free (asked only when refusing). Automatic sizing (--parallel left
/// out) is never refused, as `pool_refusal` refuses only an
/// explicit --parallel N.
fn parallel_refusal(
    a: Asked,
    plan: &SlotPlan,
    paged: bool,
    paged_miss: Option<&str>,
    vram: impl FnOnce() -> Option<(usize, usize)>,
) -> Option<String> {
    let short = a.parallel_set && a.parallel > 1 && plan.slots < a.parallel;
    if !short && (paged || !a.paged) {
        return None;
    }
    let asked = match short {
        true => format!("--parallel {}", a.parallel),
        false => "a paged KV pool (kv_pages)".into(),
    };
    let pages = paged_miss.map_or(String::new(), |m| {
        format!(": the paged KV pool doesn't fit ({m}), and reserved slots don't either")
    });
    let mem = vram().map_or(String::new(), |(need, free)| {
        format!(
            ": {} reserved slots of {} tokens need {:.2} GiB of GPU memory beside the model, \
             {:.2} GiB is free",
            a.parallel,
            plan.ctx,
            need as f64 / GIB,
            free as f64 / GIB
        )
    });
    let fits = match plan.slots {
        0 | 1 => "not even 2 fit".to_string(),
        s => format!("{s} fit"),
    };
    Some(format!(
        "{asked}{pages}{mem}; {fits}. A smaller --ctx, --kv q8 or fewer --parallel, or leave \
         --parallel out to size it automatically"
    ))
}

/// A start refused (#137: an explicit --parallel N that doesn't fit). The
/// engine sends it instead of the loaded model; `start` returns it as an
/// `InvalidInput` error carrying it, and `run` (the CLI) exits 2 with it.
#[derive(Debug)]
pub(crate) struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Whether `e` is a refused start (`Refused`).
pub(crate) fn is_refused(e: &io::Error) -> bool {
    e.get_ref().is_some_and(|i| i.is::<Refused>())
}

/// What decides one of the server's switches: its `Opts` field, its
/// variable, or neither (the default). Shared prefix KV pages (`share_on`:
/// `Opts::share`, AXON_SHARE_KV) and constrained tool calls
/// (`Opts::constrain`, AXON_CONSTRAIN).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareSet {
    Default,
    Env(bool),
    Opts(bool),
}

impl ShareSet {
    /// The value set (None: the default).
    fn value(self) -> Option<bool> {
        match self {
            ShareSet::Default => None,
            ShareSet::Env(b) | ShareSet::Opts(b) => Some(b),
        }
    }
}

/// AXON_SHARE_KV's value `v` (None: unset), spaces around it trimmed:
/// "0" off (the kill switch), "1" on, unset or empty None (the default,
/// `share_on`). Anything else is an error naming the valid values, and
/// the server refuses to start, as for a bad AXON_ADMIT (which, unlike
/// this, reads a value that isn't UTF-8 as unset; #267: until then only
/// "0" turned sharing off, so `off` and `false` read as on, and under fast
/// kernels only "1" turned it on, so `on` and `true` read as off).
fn share_env(v: Option<&str>) -> Result<Option<bool>, String> {
    match v.map(str::trim) {
        None | Some("") => Ok(None),
        Some("0") => Ok(Some(false)),
        Some("1") => Ok(Some(true)),
        Some(_) => Err(format!(
            "AXON_SHARE_KV={:?}: expected 0 (shared prefix KV pages off) or 1 (on), or unset \
             or empty for the default (on; off under fast kernels)",
            v.unwrap_or_default()
        )),
    }
}

/// Shared prefix KV pages on or off: `set` if set (`ShareSet::value`),
/// else the default, on unless `fast`, whether the backend runs fast
/// kernels (`Backend::fast_kernels`). Opt-in ("1") until the 11-12
/// decision: same bits in every gate, no measured cell worse (#210,
/// #211), #218 fixed and a soak under pool pressure
/// (docs/log/2026-11-12-share-default.md).
///
/// Under fast kernels (an FP8 checkpoint under `--numerics fast`, which
/// `--datacenter` implies) off by default (#228's review): their rows
/// change with how a prompt is chunked, so two requests' copies of a
/// block can differ in their bytes, and a request that maps another's
/// page reads KV it didn't compute. That is within fast mode's tolerance,
/// as a cached prefix is there (docs/determinism.md), but it isn't the
/// byte equality sharing rests on in exact mode, which no gate holds
/// fast mode to. "1" turns them on there too.
fn share_on(set: Option<bool>, fast: bool) -> bool {
    set.unwrap_or(!fast)
}

/// Whether the start line about shared prefix KV pages (`share_line`)
/// prints under --quiet too: when AXON_SHARE_KV set them, or fast kernels
/// turned the default off (#267). The plain default, or `Opts::share`
/// (tests, the library), only without --quiet.
fn share_said(set: ShareSet, fast: bool) -> bool {
    matches!(set, ShareSet::Env(_)) || (fast && set == ShareSet::Default)
}

/// serve's start line about shared prefix KV pages (a paged pool's), `set`
/// and `fast` as `share_on`'s: on or off, what decided it, and how to turn
/// it the other way.
fn share_line(set: ShareSet, fast: bool) -> String {
    const ON: &str = "shared prefix KV pages on";
    const OFF: &str = "shared prefix KV pages off";
    match (set, fast) {
        (ShareSet::Env(true), true) => format!(
            "{ON} under fast kernels (AXON_SHARE_KV=1): a request may read a block's KV as \
             another request's chunking computed it, within fast mode's tolerance; \
             AXON_SHARE_KV=0 turns them off"
        ),
        (ShareSet::Env(true), false) => {
            format!("{ON} (AXON_SHARE_KV=1, as the default; AXON_SHARE_KV=0 turns them off)")
        }
        (ShareSet::Env(false), _) => format!("{OFF} (AXON_SHARE_KV=0)"),
        (ShareSet::Opts(true), _) => format!("{ON} (set by the caller)"),
        (ShareSet::Opts(false), _) => format!("{OFF} (set by the caller)"),
        (ShareSet::Default, false) => {
            format!("{ON} (the default; AXON_SHARE_KV=0 turns them off)")
        }
        (ShareSet::Default, true) => format!(
            "{OFF} (the default under fast kernels: they can give two requests' copies of a \
             block different bytes; AXON_SHARE_KV=1 shares them anyway)"
        ),
    }
}

/// serve's start line about shared prefix KV pages on a MoE model's pool
/// (M3a): off, whatever `set` asked (sharing on a MoE pool is M3b's).
fn moe_share_line(set: ShareSet) -> String {
    let asked = match set {
        ShareSet::Env(true) => " (AXON_SHARE_KV=1 asked for them)",
        ShareSet::Opts(true) => " (the caller asked for them)",
        _ => "",
    };
    format!(
        "shared prefix KV pages off: a mixture-of-experts model's slot pool doesn't share them \
         yet{asked}"
    )
}

/// Whether this process's server shares prefix KV pages, for the exit
/// lines (`share_hint`). Set once at start; one server per process outside
/// the tests.
static SHARING: AtomicBool = AtomicBool::new(false);

/// What the engine's exit lines (`or_exit`, `fatal`) add while shared
/// prefix KV pages are on: their kill switch, so that whoever reads a
/// crash can rule sharing out (#228's review).
fn share_hint() -> &'static str {
    match SHARING.load(Ordering::Relaxed) {
        true => " (shared prefix KV pages are on; AXON_SHARE_KV=0 turns them off)",
        false => "",
    }
}

/// AXON_KV_PAGES=N: a paged pool of N KV pages at most (None: unset). Not
/// a positive number: Err, the server refuses to start.
fn kv_pages_env() -> Result<Option<usize>, String> {
    kv_pages_of(std::env::var("AXON_KV_PAGES").ok().as_deref())
}

/// `kv_pages_env` of the variable's value.
fn kv_pages_of(v: Option<&str>) -> Result<Option<usize>, String> {
    let Some(v) = v else {
        return Ok(None);
    };
    match v.trim().parse::<usize>() {
        Ok(n) if n > 0 => Ok(Some(n)),
        _ => Err(format!(
            "AXON_KV_PAGES={v:?}: a number of KV pages, at least 1"
        )),
    }
}

/// Whether serve's pool is paged: the GPU, batching, AXON_PAGED_KV != 0
/// (`paged_env`, read once at serve's start).
fn paged_serve(device: Device, parallel: usize, paged_env: bool) -> bool {
    device == Device::Cuda && parallel > 1 && paged_env
}

/// A paged pool's shape: up to `slots` requests of up to `cap` positions
/// over `pages` KV pages.
#[derive(Clone, Copy)]
struct PagedPlan {
    slots: usize,
    cap: usize,
    pages: usize,
}

/// The paged pool for `free` bytes of GPU memory: every byte past the
/// pool's scratch (sized by the cap), the single-request path's and
/// POOL_SPARE in pages, at most a page per position of every slot (a
/// smaller pool leaves room for the Q6_K prefill copy). The cap is the
/// context `want`, at most the pages' tokens (a request alone always has
/// its pages: idle prefixes give theirs up), a whole number of pages;
/// under 1024 (`PAGED_MIN_CAP`), or 2 slots, no pool.
fn paged_plan(
    n: &crate::cuda::qwen2::CudaQwen2,
    kv: CacheKv,
    want: usize,
    slots: usize,
    free: usize,
    exact: bool,
) -> Option<PagedPlan> {
    let fixed = |cap: usize| n.serve_paged_bytes(kv, slots, cap, 0);
    paged_plan_with(
        want,
        slots,
        free,
        exact,
        fixed,
        n.page_bytes(kv),
        PAGED_MIN_CAP,
    )
}

/// The shortest cap a dense model's paged pool is planned at: under it,
/// reserved slots (the fallback) serve better than a pool of tiny caps.
const PAGED_MIN_CAP: usize = 1024;

/// A MoE model's paged pool (M3a) for `free` bytes of GPU memory, the
/// slots of `ask` (`pool_ask`): `paged_plan_with` over the GPU half's
/// pool and view (`serve_paged_bytes`) and the MoE scratch beside them
/// (`pool_scratch_bytes`), the cap at most the context the model was
/// placed for (`ctx`), then the pages capped at the ask (`cap_pages`; else
/// the pool would take the memory the placement left free for the
/// driver, `moe::RESIDENT_HEADROOM`). The ask's default, one context's
/// pages, is the memory the placement budgeted (`moe::place_resident`).
/// The arithmetic is `moe_plan_with`'s.
fn moe_paged_plan(
    n: &crate::moe::MoeQwen3,
    kv: CacheKv,
    ctx: usize,
    ask: crate::lm::PoolAsk,
    free: usize,
    exact: bool,
) -> Option<PagedPlan> {
    let g = n.gpu_net();
    let fixed = |cap: usize| {
        g.serve_paged_bytes(kv, ask.slots, cap, 0)
            .saturating_add(n.pool_scratch_bytes(cap))
    };
    moe_plan_with(ctx, ask, free, exact, fixed, g.page_bytes(kv))
}

/// `moe_paged_plan` over a model of the memory (`paged_plan_with`'s
/// `fixed` and `page`). The whole context is planned however short (the
/// dense pool's floor, `PAGED_MIN_CAP`, is for its fallback to reserved
/// slots, which a MoE pool hasn't): `--ctx 512 --parallel 2` serves where
/// it fits (#291 review: it was refused as not fitting, told to shorten
/// --ctx). Only a cap shrunk to what the pages hold (no --ctx) is held to
/// the floor, so no plan always means a shorter --ctx (or fewer slots)
/// would be one.
fn moe_plan_with(
    ctx: usize,
    ask: crate::lm::PoolAsk,
    free: usize,
    exact: bool,
    fixed: impl Fn(usize) -> usize,
    page: usize,
) -> Option<PagedPlan> {
    let floor = ctx.min(PAGED_MIN_CAP);
    paged_plan_with(ctx, ask.slots, free, exact, fixed, page, floor)
        .map(|p| cap_pages(p, ask.pages_at(ctx)))
}

/// `p` with at most `most` pages, its cap at most what they hold (tests'
/// and AXON_KV_PAGES's smaller pools, a MoE pool's ask).
fn cap_pages(p: PagedPlan, most: usize) -> PagedPlan {
    let pages = most.min(p.pages);
    PagedPlan {
        pages,
        cap: p.cap.min(pages * PAGE_TOKENS),
        ..p
    }
}

/// `paged_plan` over a model of the memory: `fixed(cap)` the pool's and
/// the view's bytes besides the pages at a cap, `page` a page's bytes.
/// `exact` (--ctx given): the cap is `want` or there's no paged plan (the
/// caller falls back to reserved slots, one request at a time at worst):
/// at least one full sequence of --ctx always fits. A cap under `floor`
/// is no plan (`PAGED_MIN_CAP` for a dense pool, `moe_plan_with`'s).
fn paged_plan_with(
    want: usize,
    slots: usize,
    free: usize,
    exact: bool,
    fixed: impl Fn(usize) -> usize,
    page: usize,
    floor: usize,
) -> Option<PagedPlan> {
    if slots < 2 {
        return None;
    }
    let pages = |cap: usize| {
        let budget = free.checked_sub(fixed(cap).saturating_add(POOL_SPARE))?;
        Some((budget / page).min(slots * cap.div_ceil(PAGE_TOKENS)))
    };
    // The longest cap the pages hold (a longer cap's scratch leaves fewer
    // pages): the whole context, else a whole number of pages.
    let holds = |cap: usize| pages(cap).is_some_and(|p| p * PAGE_TOKENS >= cap);
    let cap = match (holds(want), exact) {
        (true, _) => want,
        (false, true) => return None,
        (false, false) => {
            let (mut lo, mut hi) = (0, want / PAGE_TOKENS);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                match holds(mid * PAGE_TOKENS) {
                    true => lo = mid,
                    false => hi = mid - 1,
                }
            }
            lo * PAGE_TOKENS
        }
    };
    (cap >= floor.max(1)).then(|| PagedPlan {
        slots,
        cap,
        pages: pages(cap).expect("holds"),
    })
}

/// RAM a CPU server's default context leaves free beyond its KV cache.
const RAM_MARGIN: u64 = 1 << 30;

const GIB: f64 = (1u64 << 30) as f64;

/// The CPU's default context: `want` if its cache (`per_pos` bytes a
/// position) fits in `avail` bytes of RAM, else the most positions that do
/// (a multiple of 1024), but never less than the old default,
/// min(want, `SPLIT_CTX`) (the cache is mapped lazily: RAM goes as the
/// context fills).
fn ram_ctx(want: usize, per_pos: u64, avail: u64) -> usize {
    if (want as u64).saturating_mul(per_pos) <= avail {
        return want;
    }
    let c = (avail / per_pos.max(1)) as usize / 1024 * 1024;
    c.max(want.min(SPLIT_CTX))
}

/// Why the GPU's default context is `c`, not the trained `want`
/// (`all_layers`: --gpu-layers put every layer there).
fn gpu_fit_note(c: usize, want: usize, kv: KvType, all_layers: bool) -> String {
    format!(
        "{c} fit in GPU memory beside the weights, of the model's {want} \
         (--ctx N for another: {}{})",
        if all_layers {
            "a longer one doesn't fit with every layer on the GPU"
        } else {
            "a longer one splits the model across the CPU and GPU, slower"
        },
        if kv == KvType::Q8 {
            ""
        } else {
            "; --kv q8 halves the KV cache"
        }
    )
}

/// The CPU's default context and why, if shorter than the trained `want`:
/// `ram_ctx` of `avail` (MemAvailable; None: unknown, want) less the
/// mapped model's `mapped` bytes and `RAM_MARGIN`.
fn cpu_ctx(want: usize, per_pos: u64, mapped: u64, avail: Option<u64>) -> (usize, Option<String>) {
    let Some(a) = avail else {
        return (want, None);
    };
    let a = a.saturating_sub(mapped).saturating_sub(RAM_MARGIN);
    let c = ram_ctx(want, per_pos, a);
    (c, (c < want).then(|| ram_note(want, per_pos, a)))
}

/// Why the CPU's default context is shorter than the trained `want`.
fn ram_note(want: usize, per_pos: u64, avail: u64) -> String {
    format!(
        "a KV cache of the model's {want} tokens takes {:.1} GiB, {:.1} GiB \
         of RAM is free beside the model (--ctx N for another)",
        (want as u64 * per_pos) as f64 / GIB,
        avail as f64 / GIB
    )
}

/// Continuous batching's shape: `slots` requests at once (1: no pool) of
/// `ctx` positions each, and why, if it isn't what was asked for.
#[derive(Debug, PartialEq, Eq)]
struct SlotPlan {
    slots: usize,
    ctx: usize,
    note: Option<String>,
}

impl SlotPlan {
    fn one(ctx: usize, note: Option<String>) -> SlotPlan {
        SlotPlan {
            slots: 1,
            ctx,
            note,
        }
    }
}

/// The longest of `hi`, then the multiples of 1024 below it, down to `lo`,
/// for which `ok` holds (it only gets harder as the context grows).
fn longest_ctx(lo: usize, hi: usize, ok: impl Fn(usize) -> bool) -> Option<usize> {
    if ok(hi) {
        return Some(hi);
    }
    let mut c = (hi - 1) / 1024 * 1024;
    while c >= lo.max(1) {
        if ok(c) {
            return Some(c);
        }
        c -= 1024;
    }
    None
}

/// Slots of continuous batching for a model loaded with a `ctx`-token
/// context, `fits(s, c)`: whether s slots of c positions fit (with the
/// single-request path's scratch: it runs in a slot). `ctx_set`: --ctx was given (`ctx`
/// is it); `parallel`: most slots (--parallel, default `PARALLEL`).
///
/// - --ctx N: the context is N, whatever --parallel says; the most slots
///   up to `parallel` that fit with it, at least 2, else one request at a
///   time.
/// - --parallel N alone: N slots, of the longest context they fit with
///   (down to 1024 positions), else one request at a time.
/// - Neither: context first, then slots. The whole context if 2 slots fit
///   with it, else the longest that does down to min(ctx, `AGENT_CTX`);
///   then the most slots (up to 8) at that context. If not even 2 fit at
///   min(ctx, AGENT_CTX), one request at a time with the whole context.
fn plan_slots(
    ctx: usize,
    ctx_set: bool,
    parallel: usize,
    parallel_set: bool,
    fits: impl Fn(usize, usize) -> bool,
) -> SlotPlan {
    if parallel <= 1 {
        return SlotPlan::one(ctx, None);
    }
    let most = |c: usize| (2..=parallel).rev().find(|&s| fits(s, c));
    if ctx_set {
        return match most(ctx) {
            Some(s) => SlotPlan {
                slots: s,
                ctx,
                note: (parallel_set && s < parallel).then(|| {
                    format!(
                        "{s} requests at once: {parallel} slots of --ctx {ctx} don't fit in GPU \
                         memory (a smaller --ctx or --kv q8 for more)"
                    )
                }),
            },
            None => SlotPlan::one(
                ctx,
                Some(format!(
                    "one request at a time: 2 slots of --ctx {ctx} don't fit in GPU memory (a \
                     smaller --ctx or --kv q8 to batch)"
                )),
            ),
        };
    }
    if parallel_set {
        return match longest_ctx(ctx.min(1024), ctx, |c| fits(parallel, c)) {
            Some(c) => SlotPlan {
                slots: parallel,
                ctx: c,
                note: (c < ctx).then(|| {
                    format!(
                        "context {c} tokens: {parallel} slots (--parallel) of {ctx} don't fit \
                         in GPU memory (fewer --parallel or --kv q8 for more)"
                    )
                }),
            },
            None => SlotPlan::one(
                ctx,
                Some(format!(
                    "one request at a time: {parallel} slots (--parallel) don't fit in GPU \
                     memory even at 1024 positions"
                )),
            ),
        };
    }
    let floor = ctx.min(AGENT_CTX);
    match longest_ctx(floor, ctx, |c| fits(2, c)) {
        Some(c) => SlotPlan {
            slots: most(c).unwrap_or(2),
            ctx: c,
            note: (c < ctx).then(|| {
                format!(
                    "context {c} tokens: the longest that 2 requests at once fit with in GPU \
                     memory, of {ctx} (--parallel 1 for {ctx}; --ctx N or --parallel N to choose)"
                )
            }),
        },
        None => {
            let at = match longest_ctx(ctx.min(1024), ctx, |c| fits(2, c)) {
                Some(c2) => format!("2 at once fit at {c2}: --ctx {c2}"),
                None => "2 at once don't fit even at 1024".into(),
            };
            SlotPlan::one(
                ctx,
                Some(format!(
                    "one request at a time, to keep the {ctx}-token context (2 slots of it \
                     don't fit in GPU memory); {at}"
                )),
            )
        }
    }
}

struct EngineOpts {
    /// Requests decoded together at most (`--parallel`); 1: one at a time.
    parallel: usize,
    parallel_set: bool,
    slot_ctx: Option<usize>,
    kv_pages: Option<usize>,
    share: Option<bool>,
    paged: Option<bool>,
    kv_grow: Option<usize>,
    prefill_chunk: usize,
    step_ms: usize,
    ready_hold: Option<Duration>,
    sched: engine::Sched,
    path: String,
    device: Device,
    gpu_layers: Option<usize>,
    gpu_experts: Option<GpuExperts>,
    kv: KvType,
    ctx: Option<usize>,
    max_draft: usize,
    draft_model: Option<String>,
    log: bool,
    generated: Arc<AtomicU64>,
    rope: crate::rope::RopeArgs,
    metrics: Arc<ops::Metrics>,
    cache_ram: tier::CacheRam,
    cache_ram_alloc: tier::Alloc,
    numerics: Numerics,
    constrain: Option<bool>,
    constrain_stall: Option<crate::constrain::Stall>,
    constrain_closer: Option<bool>,
}

/// A running server. Dropping it (or `shutdown`) stops it: the acceptor
/// and engine threads end (the engine after its current request) and the
/// model is freed; open connections finish what they are doing.
pub struct Server {
    #[cfg_attr(not(test), allow(dead_code))]
    pub addr: SocketAddr,
    accept: Option<std::thread::JoinHandle<()>>,
    engine: Option<std::thread::JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    /// Tokens generated so far, all requests (the tests watch it).
    #[cfg_attr(not(test), allow(dead_code))]
    pub generated: Arc<AtomicU64>,
    /// Completion requests handed to the engine's queue so far (the tests
    /// wait on it instead of sleeping).
    #[cfg_attr(not(test), allow(dead_code))]
    pub queued: Arc<AtomicU64>,
    #[cfg(test)]
    sh: Arc<Shared>,
}

#[cfg(test)]
impl Server {
    /// Connections waiting for (or receiving) a request (`Shared::waiting`).
    pub fn waiting(&self) -> usize {
        self.sh.waiting.len()
    }

    /// Open connections.
    pub fn conns(&self) -> usize {
        self.sh.conns.load(Ordering::Relaxed)
    }

    /// While on, every connection thread stops right after it has written
    /// a response (`Hold`), until it is turned off.
    pub fn hold(&self, on: bool) {
        self.sh.hold.set(on);
    }

    /// The KV RAM tier's fault hook (`tier::Faults`).
    pub fn tier_faults(&self) -> &tier::Faults {
        &self.sh.metrics.tier_faults
    }

    /// Claims so far that unindexed a page to write it in place
    /// (`Metrics::unindexed`).
    pub fn unindexed(&self) -> u64 {
        self.sh.metrics.unindexed.load(Ordering::Relaxed)
    }

    /// Duplicate pages swapped for the index's so far (`Metrics::swapped`).
    pub fn swapped(&self) -> u64 {
        self.sh.metrics.swapped.load(Ordering::Relaxed)
    }

    /// No prompt fed past `cap` tokens from now on (`Metrics::feed_cap`;
    /// usize::MAX: no cap).
    pub fn feed_cap(&self, cap: usize) {
        self.sh.metrics.feed_cap.store(cap, Ordering::Relaxed);
    }

    /// Requests cancelled while being fed so far: the prompt tokens fed,
    /// and of how many (`Metrics::reaped_fed`).
    pub fn reaped_fed(&self) -> Vec<(usize, usize)> {
        self.sh.metrics.reaped_fed.lock().unwrap().clone()
    }

    /// The claims that mapped pages so far: slot, tokens, a refeed's
    /// (`Metrics::claims`).
    pub fn claims(&self) -> Vec<(usize, u64, bool)> {
        self.sh.metrics.claims.lock().unwrap().clone()
    }

    /// Refed prefills that claimed a prefix again, and its tokens
    /// (`Metrics::refeed_claims`, `refeed_tokens`).
    pub fn refeed_claims(&self) -> (u64, u64) {
        let m = &self.sh.metrics;
        (
            m.refeed_claims.load(Ordering::Relaxed),
            m.refeed_tokens.load(Ordering::Relaxed),
        )
    }
}

impl Server {
    /// Serve until the acceptor ends (never, short of `shutdown` elsewhere).
    pub fn wait(mut self) -> io::Result<()> {
        if let Some(a) = self.accept.take() {
            a.join()
                .map_err(|_| io::Error::other("the acceptor thread failed"))?;
        }
        Ok(())
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(a) = self.accept.take() {
            // Wake the blocking accept.
            let _ = TcpStream::connect(self.addr);
            let _ = a.join();
        }
        if let Some(e) = self.engine.take() {
            let _ = e.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Bind, start accepting (503 until the model is loaded), load the model
/// on the engine thread; returns once it is loaded.
pub fn start(o: Opts) -> io::Result<Server> {
    if o.api_key.as_ref().is_some_and(|k| k.trim().is_empty()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an empty API key would accept an empty token",
        ));
    }
    let listener = TcpListener::bind((o.host.as_str(), o.port))?;
    let addr = listener.local_addr()?;
    let (jobs_tx, jobs_rx) = mpsc::sync_channel(o.max_queue);
    let (ready_tx, ready_rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let generated = Arc::new(AtomicU64::new(0));
    let queued = Arc::new(AtomicU64::new(0));
    let metrics = Arc::new(ops::Metrics::default());
    let eo = EngineOpts {
        metrics: metrics.clone(),
        parallel: o.parallel,
        parallel_set: o.parallel_set,
        slot_ctx: o.slot_ctx,
        kv_pages: o.kv_pages,
        share: o.share,
        paged: o.paged,
        kv_grow: o.kv_grow,
        ready_hold: o.ready_hold,
        prefill_chunk: o.prefill_chunk,
        step_ms: o.step_ms,
        sched: o.sched,
        generated: generated.clone(),
        path: o.path.clone(),
        device: o.device,
        gpu_layers: o.gpu_layers,
        gpu_experts: o.gpu_experts,
        kv: o.kv,
        ctx: o.ctx,
        max_draft: o.max_draft,
        draft_model: o.draft_model.clone(),
        log: o.log,
        rope: o.rope.clone(),
        cache_ram: o.cache_ram,
        cache_ram_alloc: o.cache_ram_alloc,
        numerics: o.numerics,
        constrain: o.constrain,
        constrain_stall: o.constrain_stall,
        constrain_closer: o.constrain_closer,
    };
    let stop2 = stop.clone();
    let engine = std::thread::Builder::new()
        .name("axon-engine".into())
        .spawn(move || engine(eo, ready_tx, jobs_rx, stop2))?;
    let model_id = o.name.clone().unwrap_or_else(|| {
        std::path::Path::new(&o.path)
            .file_stem()
            .map_or(o.path.clone(), |s| s.to_string_lossy().into_owned())
    });
    // A request's own repetition_penalty, else the server's flag, else 1
    // (off, as OpenAI and llama-server; `axon chat`'s 1.1 would quietly
    // penalize the punctuation and indentation of code and JSON).
    let mut sample = o.sample;
    sample.repeat_penalty = sample.repeat_penalty.or(Some(1.0));
    let extra = o.cors.as_ref().map_or(String::new(), |origin| {
        let vary = if origin == "*" {
            ""
        } else {
            "Vary: Origin\r\n"
        };
        format!("Access-Control-Allow-Origin: {origin}\r\n{vary}")
    });
    let sh = Arc::new(Shared {
        model: OnceLock::new(),
        model_id: model_id.clone(),
        path: o.path.clone(),
        alias: o.alias,
        no_think: o.no_think,
        think_inline: o.think_inline,
        tool_stream: o.tool_stream.unwrap_or_else(tool_stream_env),
        sample,
        max_tokens: o.max_tokens,
        extra,
        cors: o.cors.is_some(),
        max_conns: o.max_conns,
        created: unix_now(),
        jobs: jobs_tx,
        conns: AtomicUsize::new(0),
        next_id: AtomicU64::new(1),
        stop: stop.clone(),
        waiting: Default::default(),
        next_conn: AtomicU64::new(0),
        queued: queued.clone(),
        generated: generated.clone(),
        api_key: o.api_key,
        max_prompt_tokens: o.max_prompt_tokens,
        slot_idle: o.slot_idle_ms.map(Duration::from_millis),
        metrics,
        log: o.log,
        #[cfg(test)]
        hold: Hold::default(),
    });
    let sh2 = sh.clone();
    let accept = std::thread::Builder::new()
        .name("axon-accept".into())
        .spawn(move || accept_loop(listener, sh2))?;
    let mut server = Server {
        addr,
        accept: Some(accept),
        engine: Some(engine),
        stop,
        generated,
        queued,
        #[cfg(test)]
        sh: sh.clone(),
    };
    let mut l = match ready_rx.recv() {
        Ok(Ok(l)) => l,
        Ok(Err(refused)) => {
            server.shutdown();
            return Err(io::Error::new(io::ErrorKind::InvalidInput, refused));
        }
        Err(_) => {
            server.shutdown();
            return Err(io::Error::other("the engine failed to start"));
        }
    };
    if o.no_think && !l.template.as_ref().is_some_and(Template::thinks) {
        server.shutdown();
        let why = format!(
            "--no-think: {} has no <think> token (not a thinking model)",
            o.path
        );
        return Err(io::Error::new(io::ErrorKind::InvalidInput, Refused(why)));
    }
    let serve = crate::identity::serve_field(o.no_think, o.think_inline, l.no_constrain, &o.sample);
    l.identity = l.identity.with_serve(serve);
    if o.log {
        // A pulled model's name, then its file.
        let file = match o.name {
            Some(_) => format!("{}, ", o.path),
            None => String::new(),
        };
        eprintln!(
            "axon serve: {model_id} ({file}{}) on http://{addr}/v1{}",
            l.banner,
            match &l.template {
                Some(_) => String::new(),
                None => match Framing::bad_end(l.tok) {
                    Some(why) => format!(" (no chat framing: {why}: /v1/completions only)"),
                    None => " (no chat tokens: /v1/completions only)".into(),
                },
            }
        );
        eprintln!("axon serve: identity {}", l.identity.line());
    }
    let _ = sh.model.set(l);
    Ok(server)
}

fn accept_loop(listener: TcpListener, sh: Arc<Shared>) {
    for s in listener.incoming() {
        if sh.stop.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut s) = s else {
            // EMFILE and the like: don't spin.
            std::thread::sleep(Duration::from_millis(10));
            continue;
        };
        if sh.conns.load(Ordering::Relaxed) >= sh.max_conns && !sh.waiting.evict_oldest() {
            let _ = s.set_write_timeout(Some(Duration::from_secs(1)));
            let e = ApiError::new(503, "server_error", "too many connections");
            {
                let mut c = Conn::new(&mut s);
                c.extra = sh.extra.clone();
                let _ = c.respond(503, "application/json", e.json().as_bytes(), false, &[]);
            }
            // What the client already sent, unread at close, would make
            // it a reset that can destroy the 503 before the client reads it.
            let _ = s.shutdown(std::net::Shutdown::Write);
            // Only what has already arrived, and at most ACCEPT_DRAIN
            // bytes: this is the one accept thread.
            if s.set_nonblocking(true).is_ok() {
                let (mut b, mut n) = ([0u8; 4096], 0);
                while n < ACCEPT_DRAIN {
                    match io::Read::read(&mut s, &mut b) {
                        Ok(k) if k > 0 => n += k,
                        _ => break,
                    }
                }
            }
            continue;
        }
        sh.conns.fetch_add(1, Ordering::Relaxed);
        let sh2 = sh.clone();
        let spawned = std::thread::Builder::new()
            .name("axon-conn".into())
            .spawn(move || {
                let _guard = ConnGuard(&sh2.conns);
                connection(s, &sh2);
            });
        if spawned.is_err() {
            sh.conns.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn connection(s: TcpStream, sh: &Shared) {
    // SSE chunks are small: send each at once.
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(IDLE));
    let _ = s.set_write_timeout(Some(WRITE_TIMEOUT));
    let id = sh.next_conn.fetch_add(1, Ordering::Relaxed);
    let handle = s.try_clone().ok().map(Arc::new);
    let mut c = Conn::new(s);
    c.head_timeout = IDLE;
    c.extra = sh.extra.clone();
    // A request with a body but without the key is refused right after its
    // head, whatever the route (/health and OPTIONS are open only without a
    // body): its body is never buffered or parsed (nor invited by `100
    // Continue`). What the client sends anyway is drained by `linger` (at
    // most LINGER / LINGER_BYTES) so the 401 isn't lost to a reset; an
    // upload still going after LINGER can be reset before the client reads
    // the 401.
    if let Some(key) = sh.api_key.clone() {
        c.gate = Some(Box::new(move |r: &Request| {
            ops::authorized(&r.headers, &key)
        }));
    }
    loop {
        sh.waiting.set(id, handle.as_ref());
        let r = c.read_request();
        if !sh.waiting.set(id, None) && handle.is_some() {
            // Evicted (`Shared::waiting`): the socket is shut down.
            return;
        }
        match r {
            Ok(None) => return,
            Err(e) => {
                // Not the previous request's HEAD: the error has a body,
                // unless it answers a refused HEAD.
                let refused = c.refused.take();
                c.head_only = refused.as_ref().is_some_and(|(_, m)| m == "HEAD");
                let path = c.path.take();
                let route = refused.map_or("other", |(p, _)| ops::route_label(&p));
                c.on_status = Some(count(sh, route));
                if e.status == 401 {
                    let _ = unauthorized(&mut c, false, path.as_deref());
                } else {
                    let e = ApiError::new(e.status, "invalid_request_error", e.msg);
                    let body = error_body(path.as_deref(), &e);
                    let _ = c.respond(e.status, "application/json", body.as_bytes(), false, &[]);
                }
                // Counted (`on_status`): disarm it whatever happened.
                c.on_status = None;
                #[cfg(test)]
                sh.hold.here();
                // Evictable while it lingers: it serves nothing more.
                sh.waiting.set(id, handle.as_ref());
                linger(&c.s);
                sh.waiting.set(id, None);
                return;
            }
            Ok(Some(req)) => {
                c.head_only = req.method == "HEAD";
                // Counted as its response starts, before the client can
                // read it (and so look at /metrics); not if none was sent.
                c.on_status = Some(count(sh, ops::route_label(&req.path)));
                let r = route(&mut c, &req, sh);
                c.on_status = None;
                c.on_end = None;
                #[cfg(test)]
                sh.hold.here();
                match r {
                    Ok(true) if req.keep_alive => {}
                    _ => return,
                }
            }
        }
    }
}

/// `Conn::on_status` counting the response to a request on `route`
/// (`Metrics::request`): once, before the client can read it.
fn count(sh: &Shared, route: &'static str) -> http::OnStatus {
    let m = sh.metrics.clone();
    Box::new(move |status| m.request(route, status))
}

/// Before closing after an error answered mid-request (413, 431, ...):
/// stop sending, then read and drop what the client is still sending, for
/// up to `LINGER` or `LINGER_BYTES`. Closing with its bytes unread would
/// reset the connection, and a reset can destroy the error response
/// before the client reads it (it sees ECONNRESET instead of the 413).
fn linger(s: &TcpStream) {
    let _ = s.shutdown(std::net::Shutdown::Write);
    let t = Instant::now();
    let mut b = [0u8; 16384];
    let mut n = 0;
    while t.elapsed() < LINGER && n < LINGER_BYTES {
        let left = LINGER
            .saturating_sub(t.elapsed())
            .max(Duration::from_millis(1));
        if s.set_read_timeout(Some(left)).is_err() {
            return;
        }
        match io::Read::read(&mut &*s, &mut b) {
            Ok(0) | Err(_) => return,
            Ok(k) => n += k,
        }
    }
}

fn json_reply<S: io::Read + Write>(
    c: &mut Conn<S>,
    status: u16,
    body: &str,
    keep: bool,
) -> io::Result<bool> {
    c.respond(status, "application/json", body.as_bytes(), keep, &[])?;
    Ok(keep)
}

fn api_err<S: io::Read + Write>(c: &mut Conn<S>, e: ApiError, keep: bool) -> io::Result<bool> {
    json_reply(c, e.status, &e.json(), keep)
}

/// --api-key: whether `req` lacks the key it needs. Everything but /health
/// and CORS preflights needs it (a browser sends preflights without
/// credentials; they answer with headers only).
fn refused(key: Option<&str>, req: &Request) -> bool {
    key.is_some_and(|k| {
        req.path != "/health" && req.method != "OPTIONS" && !ops::authorized(&req.headers, k)
    })
}

/// `e`'s body in the shape of the API `path` belongs to: ollama's
/// `{"error": "..."}` on /api/*, else OpenAI's (also when the path isn't
/// known: a request head that didn't parse).
fn error_body(path: Option<&str>, e: &ApiError) -> String {
    if path.is_some_and(ollama::is_path) {
        ollama::error_json(&e.msg)
    } else {
        e.json()
    }
}

/// The 401 for a request to `path` without the right key.
fn unauthorized<S: io::Read + Write>(
    c: &mut Conn<S>,
    keep: bool,
    path: Option<&str>,
) -> io::Result<()> {
    let mut e = ApiError::new(401, "invalid_request_error", ops::AUTH_MSG);
    e.code = Some("invalid_api_key");
    c.respond(
        401,
        "application/json",
        error_body(path, &e).as_bytes(),
        keep,
        &[("WWW-Authenticate", "Bearer")],
    )
}

/// Answer one request; Ok(true) if the connection can take another.
fn route(c: &mut Conn<TcpStream>, req: &Request, sh: &Shared) -> io::Result<bool> {
    let keep = req.keep_alive;
    let methods = match req.path.as_str() {
        "/v1/models" | "/health" | "/identity" | "/metrics" | "/slots" => "GET, HEAD, OPTIONS",
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses" => "POST, OPTIONS",
        p => ollama::methods(p).unwrap_or(""),
    };
    if refused(sh.api_key.as_deref(), req) {
        unauthorized(c, keep, Some(&req.path))?;
        return Ok(keep);
    }
    match (req.method.as_str(), req.path.as_str()) {
        (_, _) if methods.is_empty() => {
            let e = ApiError::new(
                404,
                "invalid_request_error",
                format!("no route {}", req.path),
            );
            json_reply(c, 404, &error_body(Some(&req.path), &e), keep)
        }
        ("OPTIONS", _) => {
            // A CORS preflight (when --cors is on), or a plain OPTIONS.
            let mut h = vec![("Allow", methods)];
            if sh.cors {
                h.extend([
                    ("Access-Control-Allow-Methods", methods),
                    (
                        "Access-Control-Allow-Headers",
                        "Content-Type, Authorization",
                    ),
                    ("Access-Control-Max-Age", "86400"),
                ]);
            }
            c.respond(204, "", b"", keep, &h)?;
            Ok(keep)
        }
        ("GET" | "HEAD", "/v1/models") => {
            let Some(m) = sh.model.get() else {
                return api_err(c, loading(), keep);
            };
            let meta = serde_json::json!({"n_ctx": m.ctx, "identity": m.identity.json()});
            let mut data = vec![serde_json::json!({
                "id": sh.model_id, "object": "model", "created": sh.created, "owned_by": "axon",
                "meta": meta,
            })];
            if let Some(a) = &sh.alias {
                data.push(serde_json::json!({
                    "id": a, "object": "model", "created": sh.created, "owned_by": "axon",
                    "meta": meta,
                }));
            }
            let body = serde_json::json!({"object": "list", "data": data}).to_string();
            json_reply(c, 200, &body, keep)
        }
        ("GET" | "HEAD", "/identity") => match sh.model.get() {
            Some(m) => json_reply(c, 200, &m.identity.json().to_string(), keep),
            None => api_err(c, loading(), keep),
        },
        ("GET" | "HEAD", "/metrics") => {
            let body = sh.metrics.render(sh.generated.load(Ordering::Relaxed));
            c.respond(
                200,
                "text/plain; version=0.0.4; charset=utf-8",
                body.as_bytes(),
                keep,
                &[],
            )?;
            Ok(keep)
        }
        ("GET" | "HEAD", "/slots") => match sh.model.get() {
            Some(m) => json_reply(c, 200, &sh.metrics.slots_json(m.ctx), keep),
            None => api_err(c, loading(), keep),
        },
        ("GET" | "HEAD", "/health") => match sh.model.get() {
            Some(_) => json_reply(c, 200, "{\"status\":\"ok\"}", keep),
            None => json_reply(c, 503, "{\"status\":\"loading\"}", keep),
        },
        ("POST", "/v1/chat/completions") => completion(c, req, sh, true),
        ("POST", "/v1/completions") => completion(c, req, sh, false),
        ("POST", "/v1/responses") => responses::handle(c, req, sh),
        (m, p) if ollama::serves(m, p) => ollama::route(c, req, sh),
        (_, _) => {
            let e = ApiError::new(405, "invalid_request_error", format!("use {methods}"));
            c.respond(
                405,
                "application/json",
                error_body(Some(&req.path), &e).as_bytes(),
                keep,
                &[("Allow", methods)],
            )?;
            Ok(keep)
        }
    }
}

/// /v1/chat/completions (`chat`) and /v1/completions.
fn completion(c: &mut Conn<TcpStream>, req: &Request, sh: &Shared, chat: bool) -> io::Result<bool> {
    // Its arrival (the body read): TTFT counts tokenizing and the queue too.
    let arrived = Instant::now();
    let out = if chat { Out::Chat } else { Out::Text };
    if sh.model.get().is_none() {
        return out.err(c, loading(), req.keep_alive);
    }
    match api::parse(&req.body, chat) {
        Ok(g) => run_request(c, req, sh, g, out, arrived),
        Err(e) => out.err(c, e, req.keep_alive),
    }
}

fn loading() -> ApiError {
    ApiError::new(
        503,
        "server_error",
        "the model is loading; try again shortly",
    )
}

/// The API a generation request came in on: how it is answered. Every
/// route turns its body into a `GenReq` (the chat-completions request),
/// and `run_request` runs it the one way.
pub(crate) enum Out {
    Chat,
    Text,
    /// /v1/responses (responses.rs).
    Responses(Box<responses::Req>),
    /// /api/chat and /api/generate (ollama.rs).
    Ollama(Box<ollama::Req>),
}

impl Out {
    /// An error in this API's shape.
    fn err<S: io::Read + Write>(
        &self,
        c: &mut Conn<S>,
        e: ApiError,
        keep: bool,
    ) -> io::Result<bool> {
        match self {
            Out::Ollama(_) => json_reply(c, e.status, &ollama::error_json(&e.msg), keep),
            _ => api_err(c, e, keep),
        }
    }

    /// The request field a prompt-size error names.
    fn prompt_param(&self, g: &api::GenReq) -> &'static str {
        match (self, &g.prompt) {
            (Out::Responses(_), _) => "input",
            (_, Prompt::Chat { .. }) => "messages",
            (_, Prompt::Text(_)) => "prompt",
        }
    }

    fn id_prefix(&self) -> &'static str {
        match self {
            Out::Chat => "chatcmpl",
            Out::Text => "cmpl",
            Out::Responses(_) => "resp",
            Out::Ollama(_) => "ollama",
        }
    }
}

/// Run a parsed generation request and answer it in `out`'s shape.
fn run_request(
    c: &mut Conn<TcpStream>,
    req: &Request,
    sh: &Shared,
    g: api::GenReq,
    out: Out,
    arrived: Instant,
) -> io::Result<bool> {
    let keep = req.keep_alive;
    let Some(m) = sh.model.get() else {
        return out.err(c, loading(), keep);
    };
    let created = unix_now();
    if let Some(m) = &g.model
        && !sh.serves(m)
    {
        let mut e = ApiError::new(
            404,
            "invalid_request_error",
            format!("model '{m}' not found; this server has '{}'", sh.model_id),
        );
        e.param = Some("model");
        e.code = Some("model_not_found");
        return out.err(c, e, keep);
    }
    // More bytes than the context's worth of the longest token: more
    // tokens than the context, without spending the time to encode them.
    let bytes = match &g.prompt {
        Prompt::Chat { messages, .. } => messages.iter().map(|m| m.content.len()).sum(),
        Prompt::Text(s) => s.len(),
    } + g.tools.as_ref().map_or(0, tools::ToolReq::extra_bytes);
    let too_long = |n: String| {
        let mut e = ApiError::bad(
            out.prompt_param(&g),
            format!(
                "the prompt is {n}; the context is {} tokens ({})",
                m.ctx, m.ctx_why
            ),
        );
        e.code = Some("context_length_exceeded");
        e
    };
    if bytes > m.ctx.saturating_mul(m.max_token_bytes) {
        return out.err(c, too_long(format!("{bytes} bytes")), keep);
    }
    // --max-prompt-tokens: refused before prefill (and, past its bytes'
    // worth of the longest token, before encoding).
    let over_max = |n: String| {
        sh.metrics.refused_prompts.fetch_add(1, Ordering::Relaxed);
        let mut e = ApiError::bad(
            out.prompt_param(&g),
            format!(
                "the prompt is {n}; this server takes at most {} (--max-prompt-tokens)",
                sh.max_prompt_tokens.unwrap_or(0)
            ),
        );
        e.code = Some("context_length_exceeded");
        e
    };
    if let Some(max) = sh.max_prompt_tokens
        && bytes > max.saturating_mul(m.max_token_bytes)
    {
        return out.err(c, over_max(format!("{bytes} bytes")), keep);
    }
    let mut parser = None;
    let mut channels = None;
    // A call the prompt opened (tool_choice required or named): its text.
    let mut seed = None;
    let (prompt, stop_ids, think) = match &g.prompt {
        Prompt::Chat { messages, no_think } => {
            let Some(t) = &m.template else {
                let msg = match Framing::bad_end(m.tok) {
                    Some(why) => {
                        format!("this model has no chat framing: {why}; use /v1/completions")
                    }
                    None => {
                        "this model has no chat tokens (ChatML, Llama 3, Mistral or Gemma); use \
                             /v1/completions"
                            .into()
                    }
                };
                return out.err(c, ApiError::new(400, "invalid_request_error", msg), keep);
            };
            let no_think = no_think.unwrap_or(sh.no_think) && t.thinks();
            channels = chat::Channels::new(&t.fr).filter(|_| !sh.think_inline);
            let think = t
                .think
                .as_ref()
                .filter(|_| !no_think && !sh.think_inline)
                .map(|&(o, c, _)| (o, c));
            match &g.tools {
                None => (
                    t.render(m.tok, messages, no_think),
                    t.stop().to_vec(),
                    think,
                ),
                Some(tr) => match tools::render(t, m.tok, tr, no_think) {
                    Ok(r) => {
                        parser = r.parser;
                        seed = r.seed;
                        // Harmony: calls are told apart by channel. With
                        // --think-inline the raw reply is the content.
                        let mut stop = t.stop().to_vec();
                        if let Some(ch) = r.channels {
                            if sh.think_inline {
                                parser = None;
                            } else {
                                // `<|call|>` ends the reply through the
                                // splitter, which must see it to tell a
                                // closed call from a cut one.
                                stop.retain(|&i| Some(i) != ch.call_token());
                                channels = Some(ch);
                            }
                        }
                        let think = think.filter(|_| !r.no_reasoning);
                        (r.ids, stop, think)
                    }
                    Err(e) => return out.err(c, e, keep),
                },
            }
        }
        // As `axon gen`: BOS if the model adds one, its end-of-generation set.
        Prompt::Text(s) => (m.tok.encode_prompt(s), m.tok.eog(), None),
    };
    // Constrained tool calls (`Opts::constrain`): a Hermes call held to the
    // request's tools (their names) and JSON arguments. tool_choice auto:
    // armed until the reply's `<tool_call>` (outside its reasoning), then
    // again after each call. required or named: engaged from the reply's
    // first token, where the prompt's call text left it. No tools offered
    // (only tool turns in the history), or none chosen: free. A call that
    // stalls ends the reply there (only its stop tokens), the call cut off
    // unclosed: the parser returns it as a call cut mid-arguments. One the grammar can't
    // hold goes free: counted, and each reason said once.
    let constraint = match (&g.tools, &m.constrain) {
        (Some(tr), Some(h)) if parser.is_some() && !tr.tools.is_empty() => {
            let made = h.grammar(&tr.names()).and_then(|gr| match &seed {
                None => Ok(crate::constrain::Constraint::new(gr).with_think(think)),
                Some(s) => crate::constrain::Constraint::forced(gr, s.as_bytes())
                    .map_err(|e| e.to_string()),
            });
            match made {
                Ok(c) => Some(c.with_end(&stop_ids)),
                Err(why) => {
                    if h.unheld(&why) || debug() {
                        eprintln!(
                            "axon serve: a tools request left unconstrained: {why} (said once a \
                             reason; axon_constraint_unheld_total counts them)"
                        );
                    }
                    None
                }
            }
        }
        _ => None,
    };
    let constraint_field = (constraint.as_ref()).map(|c| c.grammar().field().to_string());
    if prompt.is_empty() {
        return out.err(c, ApiError::bad("prompt", "the prompt is empty"), keep);
    }
    if prompt.len() >= m.ctx {
        return out.err(c, too_long(format!("{} tokens", prompt.len())), keep);
    }
    if sh.max_prompt_tokens.is_some_and(|max| prompt.len() > max) {
        return out.err(c, over_max(format!("{} tokens", prompt.len())), keep);
    }
    // OpenAI's APIs stream a call as it is generated (#260); ollama's calls
    // are whole objects, so its replies decide each call whole.
    let stream_calls = parser.is_some() && sh.tool_stream && !matches!(out, Out::Ollama(_));
    if let Some(p) = parser.as_mut() {
        p.configure(stream_calls, Some(sh.metrics.clone()));
    }
    let n = sh.next_id.fetch_add(1, Ordering::Relaxed);
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = Job {
        n_gen: g
            .max_tokens
            .unwrap_or(usize::MAX)
            .min(sh.max_tokens.unwrap_or(usize::MAX))
            .min(m.ctx - prompt.len()),
        prompt,
        sample: api::sampling(&g.sample, &sh.sample, crate::sample::DEFAULT_TEMP),
        stop_ids,
        stops: g.stop.clone(),
        think,
        channels,
        stream_calls,
        cancel: cancel.clone(),
        tx,
        id: n,
        arrived,
        keys: Default::default(),
        constraint,
    };
    match sh.jobs.try_send(job) {
        Ok(()) => {
            sh.queued.fetch_add(1, Ordering::Relaxed);
        }
        Err(mpsc::TrySendError::Full(_)) => {
            return out.err(
                c,
                ApiError::new(503, "server_error", "too many queued requests"),
                keep,
            );
        }
        Err(mpsc::TrySendError::Disconnected(_)) => {
            return out.err(
                c,
                ApiError::new(503, "server_error", "the server is shutting down"),
                false,
            );
        }
    }
    let id = match out {
        // Keys of the in-memory store (previous_response_id): unguessable,
        // and unique in the process, not only per server.
        Out::Responses(_) => responses::fresh_id(),
        _ => format!("{}-{n:x}{:x}", out.id_prefix(), sh.created),
    };
    let model = g.model.as_deref().unwrap_or(&sh.model_id);
    // A constrained request's bits are its grammar's too: its fingerprint
    // says so (the maintainer's ruling 1 on the spec's §6: the serve field,
    // per request; unconstrained ones keep the server's).
    let fp = match &constraint_field {
        Some(f) => (m.identity.clone())
            .with_serve_extra(crate::identity::constrain_field(f))
            .fingerprint(),
        None => m.identity.fingerprint(),
    };
    let model = (model, fp);
    // Out of flight just before the response's last write (`on_end`): a
    // client that has all of it never sees it counted (#112). Else (an
    // error, a client gone) as the handler returns.
    let flight = InFlight::new(sh.metrics.clone());
    c.on_end = Some(Box::new(move || drop(flight)));
    let mut ev = Events::new(&rx, &sh.metrics, arrived);
    ev.log = sh.log;
    let r = if g.stream {
        if let Some(idle) = sh.slot_idle {
            ev.stall = Some(ops::Stall::new(idle));
            // Never slower than without the flag.
            let _ = c.s.set_write_timeout(Some(idle.min(WRITE_TIMEOUT)));
        }
        let r = match &out {
            Out::Chat | Out::Text => {
                let chat = matches!(out, Out::Chat);
                stream(c, req, &g, &mut ev, chat, &id, model, created, parser)
            }
            Out::Responses(x) => {
                responses::stream(c, req, x, m.tok, &mut ev, &id, model, created, parser)
            }
            Out::Ollama(x) => ollama::stream(c, req, x, &mut ev, model, arrived, parser),
        };
        let _ = c.s.set_write_timeout(Some(WRITE_TIMEOUT));
        r
    } else {
        match &out {
            Out::Chat | Out::Text => {
                let chat = matches!(out, Out::Chat);
                whole(c, keep, &mut ev, chat, &id, model, created, parser)
            }
            Out::Responses(x) => {
                responses::whole(c, keep, x, m.tok, &mut ev, &id, model, created, parser)
            }
            Out::Ollama(x) => ollama::whole(c, keep, x, &mut ev, model, arrived, parser),
        }
    };
    // A write blocked for the stall time is a stalled client too.
    let blocked = |e: &io::Error| {
        matches!(
            e.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        )
    };
    let blocked = g.stream && sh.slot_idle.is_some() && r.as_ref().is_err_and(blocked);
    if ev.stalled || blocked {
        sh.metrics.idle_evictions.fetch_add(1, Ordering::Relaxed);
        if sh.log {
            eprintln!("axon serve: #{n} cancelled: its client stopped reading (--slot-idle-ms)");
        }
    }
    if !matches!(r, Ok(true)) {
        cancel.store(true, Ordering::Relaxed);
    }
    // Tests (`Server::hold`): the response is written, the handler not yet
    // returned.
    #[cfg(test)]
    sh.hold.here();
    c.on_end = None;
    r
}

/// Counts a request in flight (`Metrics::in_flight`) while it lives.
struct InFlight(Arc<ops::Metrics>);

impl InFlight {
    fn new(m: Arc<ops::Metrics>) -> InFlight {
        m.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight(m)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A request's events from the engine, as the connection receives them:
/// the time to its first text and between texts, its usage (/metrics),
/// and with `stall` (`--slot-idle-ms`), whether its client stopped reading.
struct Events<'a> {
    rx: &'a mpsc::Receiver<Event>,
    m: &'a ops::Metrics,
    arrived: Instant,
    last: Option<Instant>,
    stall: Option<ops::Stall>,
    /// `stall` ended the request.
    stalled: bool,
    /// Warnings on stderr (not --quiet).
    log: bool,
}

impl<'a> Events<'a> {
    fn new(rx: &'a mpsc::Receiver<Event>, m: &'a ops::Metrics, arrived: Instant) -> Events<'a> {
        Events {
            rx,
            m,
            arrived,
            last: None,
            stall: None,
            stalled: false,
            log: false,
        }
    }

    fn seen(&mut self, e: Event) -> Event {
        let now = Instant::now();
        match &e {
            // Text events are never empty; a Done without text isn't a first token.
            Event::Text { .. } if self.last.is_none() => {
                self.m.ttft.observe(now - self.arrived);
                self.last = Some(now);
            }
            Event::Text { .. } => {
                if let Some(t) = self.last.replace(now) {
                    self.m.itl.observe(now - t);
                }
            }
            _ => {}
        }
        if let Event::Done { usage, .. } = &e {
            let m = self.m;
            m.prompt_tokens
                .fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
            m.cached_tokens
                .fetch_add(usage.cached_tokens as u64, Ordering::Relaxed);
        }
        e
    }

    /// An event already there.
    fn try_next(&mut self) -> Option<Event> {
        let e = self.rx.try_recv().ok()?;
        Some(self.seen(e))
    }

    /// The next event, checking every `POLL` (or a quarter of the stall
    /// time, if shorter) that the client is still there (`checked`: when it
    /// last was) and, with `stall`, still reading, also while events keep
    /// coming: a whole (non-streamed) response writes nothing until the
    /// end, so before, a client that left mid-generation went unnoticed and
    /// the engine ran on to max_tokens or the context's end (minutes at
    /// --ctx 32768) while every later request waited. None: it isn't there
    /// (or the engine is gone).
    fn next(&mut self, c: &Conn<TcpStream>, checked: &mut Instant) -> Option<Event> {
        let poll = self.stall.as_ref().map_or(POLL, |s| {
            POLL.min(s.idle() / 4).max(Duration::from_millis(5))
        });
        loop {
            if checked.elapsed() >= poll {
                *checked = Instant::now();
                if c.s.closed() {
                    return None;
                }
                if let Some(s) = self.stall.as_mut()
                    && s.check(c.written, ops::unacked_or_warn(&c.s, self.log))
                {
                    self.stalled = true;
                    return None;
                }
            }
            match self.rx.recv_timeout(poll) {
                Ok(e) => return Some(self.seen(e)),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn whole(
    c: &mut Conn<TcpStream>,
    keep: bool,
    ev: &mut Events,
    chat: bool,
    id: &str,
    // The model's name and the fingerprint.
    model: (&str, String),
    created: u64,
    parser: Option<tools::Parser>,
) -> io::Result<bool> {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut checked = Instant::now();
    loop {
        match ev.next(c, &mut checked) {
            None => return Ok(false),
            Some(Event::Text {
                content: t,
                reasoning: r,
            }) => {
                content.push_str(&t);
                reasoning.push_str(&r);
            }
            Some(Event::Error(m)) => {
                return api_err(c, ApiError::new(500, "server_error", m), keep);
            }
            Some(Event::Done { usage, finish }) => {
                if let Some(mut p) = parser {
                    // Tools: the reply's text into content and calls.
                    let (mut text, mut calls) = (String::new(), Vec::new());
                    for piece in p.push(&content).into_iter().chain(p.finish()) {
                        match piece {
                            tools::Piece::Text(t) => text.push_str(&t),
                            tools::Piece::Call(c) => calls.push(c),
                            // A streamed call's pieces: its `Call` is whole.
                            tools::Piece::Head(_) | tools::Piece::Args(_) => {}
                        }
                    }
                    let h = api::head(id, "chat.completion", created, model.0, &model.1);
                    let body = if calls.is_empty() {
                        api::chat_response(&h, &text, &reasoning, finish, &usage)
                    } else {
                        let finish = if finish == "stop" {
                            "tool_calls"
                        } else {
                            finish
                        };
                        tools::chat_response(&h, &text, &reasoning, &calls, finish, &usage)
                    };
                    return json_reply(c, 200, &body, keep);
                }
                let body = if chat {
                    let h = api::head(id, "chat.completion", created, model.0, &model.1);
                    api::chat_response(&h, &content, &reasoning, finish, &usage)
                } else {
                    let h = api::head(id, "text_completion", created, model.0, &model.1);
                    api::text_response(&h, &content, finish, &usage)
                };
                return json_reply(c, 200, &body, keep);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream(
    c: &mut Conn<TcpStream>,
    req: &Request,
    g: &api::GenReq,
    rx: &mut Events,
    chat: bool,
    id: &str,
    // The model's name and the fingerprint.
    model: (&str, String),
    created: u64,
    mut parser: Option<tools::Parser>,
) -> io::Result<bool> {
    let keep = req.keep_alive && req.minor == 1;
    c.start_stream(200, "text/event-stream", req.minor, keep)?;
    let h = api::head(
        id,
        if chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        },
        created,
        model.0,
        &model.1,
    );
    // With include_usage every chunk has `"usage": null` but the last (OpenAI's shape).
    let u = |j: String| {
        if g.include_usage {
            api::null_usage(j)
        } else {
            j
        }
    };
    if chat {
        c.send(api::sse(&u(api::chat_chunk(&h, true, "", "", None))).as_bytes())?;
    }
    let mut buf = String::new();
    // Tools: the content and calls the parser has decided, as chunks. A
    // streamed call: a chunk with its id and name, then one per piece of its
    // arguments (OpenAI's shape); a call decided whole: the same two chunks
    // at once.
    let mut ncalls = 0;
    let mut streaming = false;
    let mut pieces = |buf: &mut String, ps: Vec<tools::Piece>| {
        for p in ps {
            match p {
                tools::Piece::Text(t) => {
                    buf.push_str(&api::sse(&u(api::chat_chunk(&h, false, &t, "", None))));
                }
                tools::Piece::Head(call) => {
                    buf.push_str(&api::sse(&u(tools::call_head_chunk(&h, ncalls, &call))));
                    streaming = true;
                }
                tools::Piece::Args(a) => {
                    buf.push_str(&api::sse(&u(tools::call_args_chunk(&h, ncalls, &a))));
                }
                tools::Piece::Call(call) => {
                    if !std::mem::replace(&mut streaming, false) {
                        for j in tools::call_chunks(&h, ncalls, &call) {
                            buf.push_str(&api::sse(&u(j)));
                        }
                    }
                    ncalls += 1;
                }
            }
        }
    };
    let mut checked = Instant::now();
    let mut ev = rx.next(c, &mut checked);
    loop {
        // Everything already there goes out in one write.
        let mut done = false;
        while let Some(e) = ev {
            match e {
                Event::Text { content, reasoning } if parser.is_some() => {
                    if !reasoning.is_empty() {
                        let j = api::chat_chunk(&h, false, "", &reasoning, None);
                        buf.push_str(&api::sse(&u(j)));
                    }
                    if let Some(p) = parser.as_mut() {
                        pieces(&mut buf, p.push(&content));
                    }
                }
                Event::Text { content, reasoning } => {
                    let j = if chat {
                        api::chat_chunk(&h, false, &content, &reasoning, None)
                    } else {
                        api::text_chunk(&h, &content, None)
                    };
                    buf.push_str(&api::sse(&u(j)));
                }
                Event::Error(m) => {
                    let e = ApiError::new(500, "server_error", m);
                    buf.push_str(&api::sse(&e.json()));
                    buf.push_str(api::SSE_DONE);
                    done = true;
                }
                Event::Done { usage, mut finish } => {
                    if let Some(p) = parser.as_mut() {
                        pieces(&mut buf, p.finish());
                        if p.calls() > 0 && finish == "stop" {
                            finish = "tool_calls";
                        }
                    }
                    let j = if chat {
                        api::chat_chunk(&h, false, "", "", Some(finish))
                    } else {
                        api::text_chunk(&h, "", Some(finish))
                    };
                    buf.push_str(&api::sse(&u(j)));
                    if g.include_usage {
                        buf.push_str(&api::sse(&api::usage_chunk(&h, &usage)));
                    }
                    buf.push_str(api::SSE_DONE);
                    done = true;
                }
            }
            if done {
                break;
            }
            ev = rx.try_next();
        }
        if done {
            c.end_stream(buf.as_bytes())?;
            return Ok(keep);
        }
        c.send(buf.as_bytes())?;
        buf.clear();
        ev = rx.next(c, &mut checked);
        if ev.is_none() {
            return Ok(false);
        }
    }
}

pub(crate) const SERVE_USAGE: &str = "usage: axon serve <model.gguf> [--host H] [--port P] [--ctx N] [--device D] \
     [--gpu-layers N] [--gpu-experts N|auto] [--kv T] [--draft K] [--draft-model PATH] [--alias NAME] [--max-tokens N] \
     [--cors [ORIGIN]] [--max-conns N] [--max-queue N] [--parallel N] [--prefill-chunk N] \
     [--step-ms MS] [--step-tokens N] [--admit-order sjf|fifo] [--admit-age-ms MS] [--prefill-lanes N] \
     [--api-key KEY] [--max-prompt-tokens N] [--slot-idle-ms MS] [--cache-ram BYTES|auto|off] \
     [--numerics exact|fast] [--datacenter] [--no-constrain] [--no-think] [--think-inline] [--quiet] \
     [sampling flags] [rope flags] (axon serve --help: what each does)";

/// `serve`'s flags without a value, as `run` parses them. With
/// `VALUE_FLAGS`, `--cors [ORIGIN]` and the sampling and rope flags
/// (`SampleArgs::is_flag`, `rope::FLAGS`), every flag it takes: the help
/// lists each one (cli.rs, `serve_help_lists_every_flag`).
pub(crate) const SWITCHES: &[&str] = &[
    "--no-think",
    "--think-inline",
    "--quiet",
    "--datacenter",
    "--no-constrain",
];

/// `serve`'s flags that take a value, as `run` parses them.
pub(crate) const VALUE_FLAGS: &[&str] = &[
    "--host",
    "--port",
    "--ctx",
    "--draft",
    "--draft-model",
    "--device",
    "--gpu-layers",
    "--gpu-experts",
    "--kv",
    "--alias",
    "--max-tokens",
    "--max-conns",
    "--max-queue",
    "--parallel",
    "--prefill-chunk",
    "--prefill-ms",
    "--step-ms",
    "--step-tokens",
    "--admit-order",
    "--admit-age-ms",
    "--prefill-lanes",
    "--api-key",
    "--max-prompt-tokens",
    "--cache-ram",
    "--slot-idle-ms",
    "--numerics",
];

/// Old names `run` still takes (in `VALUE_FLAGS`), each said in its new
/// name's help line: the help test's list.
#[cfg(test)]
pub(crate) const OLD_FLAGS: &[&str] = &["--prefill-ms"];

/// AXON_API_KEY's key: trimmed (a secret file's trailing newline); set but
/// blank, or not UTF-8, is an error, not a server without auth.
fn env_key(v: Option<std::ffi::OsString>) -> Result<Option<String>, &'static str> {
    let Some(v) = v else {
        return Ok(None);
    };
    let v = v
        .into_string()
        .map_err(|_| "AXON_API_KEY is not valid UTF-8: give a key in UTF-8 (or --api-key)")?;
    match v.trim() {
        "" => Err("AXON_API_KEY is set but empty: unset it, or give a key"),
        k => Ok(Some(k.to_string())),
    }
}

/// The server's key and where it came from: `--api-key`'s (`flag`; then
/// `env` is never read), else AXON_API_KEY's (`env_key`).
fn api_key_of(
    flag: Option<String>,
    env: impl FnOnce() -> Option<std::ffi::OsString>,
) -> Result<(Option<String>, &'static str), &'static str> {
    match flag {
        Some(k) => Ok((Some(k), "--api-key")),
        None => Ok((env_key(env())?, "AXON_API_KEY")),
    }
}

/// One of `SWITCHES`, into `o` (`--datacenter` into `datacenter`). Each
/// switch has its own arm: one in `SWITCHES` without an arm panics here
/// instead of acting as another switch, as it did when the last arm was
/// `--quiet`'s fallback (#280 review). `switches_each_set_their_own`
/// runs every entry through it.
fn switch(f: &str, o: &mut Opts, datacenter: &mut bool) {
    match f {
        "--no-think" => o.no_think = true,
        "--think-inline" => o.think_inline = true,
        "--quiet" => o.log = false,
        "--datacenter" => *datacenter = true,
        "--no-constrain" => o.constrain = Some(false),
        _ => unreachable!("{f} is in SWITCHES with no arm"),
    }
}

/// `serve` subcommand: args = [axon, serve, model, flags...]
pub fn run(args: &[String]) -> io::Result<()> {
    // `-h` / `--help` anywhere among serve's arguments (#252): the help on
    // stdout and exit 0, before the model is resolved (a name not pulled
    // yet is a usage error) or any other argument is read.
    if args.iter().skip(2).any(|a| a == "-h" || a == "--help") {
        println!("{}", crate::cli::help());
        return Ok(());
    }
    let Some(path) = args.get(2).filter(|p| !p.starts_with('-')) else {
        crate::fail(SERVE_USAGE);
    };
    // `model_arg` returns a path that exists as given; anything else it
    // returns is what `axon pull` resolved the name to.
    let resolved = crate::model_arg(path);
    let mut o = Opts {
        name: (resolved != *path).then(|| path.clone()),
        path: resolved,
        host: "127.0.0.1".into(),
        port: 8080,
        device: crate::device_env(),
        gpu_layers: None,
        gpu_experts: None,
        kv: crate::kv_env(),
        ctx: None,
        max_draft: 0,
        draft_model: crate::draft::model_env(),
        sample: SampleArgs::default(),
        no_think: false,
        think_inline: false,
        alias: None,
        log: true,
        max_tokens: None,
        cors: None,
        max_conns: MAX_CONNS,
        max_queue: MAX_QUEUE,
        parallel: PARALLEL,
        parallel_set: false,
        slot_ctx: None,
        kv_pages: None,
        share: None,
        tool_stream: None,
        paged: None,
        kv_grow: None,
        ready_hold: None,
        prefill_chunk: engine::PREFILL_CHUNK,
        step_ms: engine::STEP_MS,
        sched: engine::Sched::default(),
        rope: Default::default(),
        api_key: None,
        max_prompt_tokens: None,
        slot_idle_ms: None,
        cache_ram: tier::CacheRam::Bytes(0),
        cache_ram_alloc: tier::Alloc::from_env(),
        numerics: Numerics::Exact,
        constrain: None,
        constrain_stall: None,
        constrain_closer: None,
    };
    let mut k = None;
    let key_from;
    let (mut datacenter, mut numerics) = (false, None);
    let mut i = 3;
    while i < args.len() {
        let f = args[i].as_str();
        match f {
            _ if SWITCHES.contains(&f) => {
                switch(f, &mut o, &mut datacenter);
                i += 1;
                continue;
            }
            "--cors" => {
                // The origin is optional: `--cors` alone allows any (*).
                match args.get(i + 1).filter(|v| !v.starts_with("--")) {
                    Some(v) => {
                        o.cors = Some(v.clone());
                        i += 2;
                    }
                    None => {
                        o.cors = Some("*".into());
                        i += 1;
                    }
                }
                continue;
            }
            _ if SampleArgs::is_flag(f) => {
                o.sample
                    .set(f, args.get(i + 1).map(String::as_str))
                    .unwrap_or_else(|e| crate::fail(&e));
                i += 2;
                continue;
            }
            _ if crate::rope::RopeArgs::is_flag(f) => {
                o.rope
                    .set(f, args.get(i + 1).map(String::as_str))
                    .unwrap_or_else(|e| crate::fail(&e));
                i += 2;
                continue;
            }
            _ if VALUE_FLAGS.contains(&f) => {}
            _ => crate::fail(&format!("unknown argument '{f}' for serve")),
        }
        let Some(v) = args.get(i + 1) else {
            crate::fail(&format!("{f} needs a value"));
        };
        let whole = |pos: bool| {
            v.parse::<usize>()
                .ok()
                .filter(|&n| n > 0 || !pos)
                .unwrap_or_else(|| crate::fail(&format!("{f} needs a whole number, got '{v}'")))
        };
        match f {
            "--host" => o.host = v.clone(),
            "--alias" => o.alias = Some(v.clone()),
            "--draft-model" if v.is_empty() => crate::fail("--draft-model needs a path"),
            "--draft-model" => o.draft_model = Some(v.clone()),
            "--device" => o.device = Device::parse(v).unwrap_or_else(|e| crate::fail(&e)),
            "--kv" => o.kv = crate::kv_flag(Some(v)),
            "--numerics" => numerics = Some(crate::numerics_flag(Some(v))),
            "--port" => {
                o.port = v.parse::<u16>().unwrap_or_else(|_| {
                    crate::fail(&format!("--port needs a port number, got '{v}'"))
                })
            }
            "--ctx" => o.ctx = Some(whole(true)),
            "--gpu-layers" => o.gpu_layers = Some(whole(false)),
            "--gpu-experts" => {
                o.gpu_experts = Some(GpuExperts::parse(v).unwrap_or_else(|e| crate::fail(&e)))
            }
            "--max-tokens" => o.max_tokens = Some(whole(true)),
            "--max-conns" => o.max_conns = whole(true),
            "--max-queue" => o.max_queue = whole(true),
            "--prefill-chunk" => o.prefill_chunk = whole(false),
            // --prefill-ms: the old name of --step-ms (one release).
            "--step-ms" | "--prefill-ms" => o.step_ms = whole(false),
            "--step-tokens" => o.sched.step_tokens = whole(false),
            "--admit-age-ms" => o.sched.age_ms = whole(false) as u64,
            "--prefill-lanes" => o.sched.lanes = whole(false),
            "--admit-order" => {
                o.sched.order = match v.as_str() {
                    "sjf" => engine::AdmitOrder::Sjf,
                    "fifo" => engine::AdmitOrder::Fifo,
                    _ => crate::fail(&format!("--admit-order needs sjf or fifo, got '{v}'")),
                }
            }
            "--api-key" if v.trim().is_empty() || v.trim() != v => {
                crate::fail("--api-key needs a key (no spaces around it)")
            }
            "--api-key" => o.api_key = Some(v.clone()),
            "--max-prompt-tokens" => o.max_prompt_tokens = Some(whole(true)),
            "--cache-ram" => {
                o.cache_ram = tier::CacheRam::parse(v).unwrap_or_else(|e| crate::fail(&e))
            }
            "--slot-idle-ms" => {
                let n = whole(true) as u64;
                if n < MIN_SLOT_IDLE_MS {
                    crate::fail(&format!(
                        "--slot-idle-ms {n}: at least {MIN_SLOT_IDLE_MS} (delayed ACKs and \
                         retransmits pause a live client's acknowledgements for hundreds of ms)"
                    ));
                }
                o.slot_idle_ms = Some(n);
            }
            "--parallel" => {
                o.parallel = whole(true);
                o.parallel_set = true;
            }
            "--draft" => k = Some(whole(false)),
            // The guard above let only VALUE_FLAGS through: a flag added
            // there needs its arm here (it is not --draft by default).
            _ => unreachable!("{f} is in VALUE_FLAGS with no value arm"),
        }
        i += 2;
    }
    o.numerics = datacenter_numerics(datacenter, numerics);
    if datacenter && o.log {
        eprintln!(
            "axon serve: --datacenter: --numerics {}{}",
            o.numerics,
            if numerics.is_some() {
                " (given explicitly)"
            } else {
                ""
            }
        );
    }
    // Shortest-first without an age bound (`--admit-age-ms 0`): a long prompt
    // can wait behind shorter ones for as long as they keep coming.
    if o.sched.order == engine::AdmitOrder::Sjf && o.sched.age_ms == 0 {
        eprintln!(
            "axon serve: --admit-age-ms 0 with --admit-order sjf (the default) removes the \
             starvation bound: a long prompt can wait as long as shorter ones keep arriving"
        );
    }
    // AXON_API_KEY keeps the key out of `ps`; --api-key wins over it (the
    // variable isn't even read then). A secret file's trailing newline is
    // trimmed; set but blank, or not UTF-8, is an error (auth was asked for).
    let (key, from) = api_key_of(o.api_key.take(), || std::env::var_os("AXON_API_KEY"))
        .unwrap_or_else(|e| crate::fail(e));
    (o.api_key, key_from) = (key, from);
    o.max_draft = crate::draft::draft_k(k.or_else(crate::draft_env_set), o.draft_model.is_some());
    crate::check_stream_decode(o.max_draft);
    if o.log {
        // Never the key itself.
        if o.api_key.is_some() {
            eprintln!("axon serve: api key: on (from {key_from})");
        }
        if o.slot_idle_ms.is_some() && !ops::OUTQ_PROBE {
            eprintln!(
                "axon serve: --slot-idle-ms: this platform can't read a socket's unacknowledged \
                 bytes; only a write blocked for the idle time is detected (once the client's and \
                 the server's buffers are full: minutes for a slow stream)"
            );
        }
    }
    match start(o) {
        Ok(s) => s.wait(),
        // A refused start (#137) is a usage error: exit 2, as `crate::fail`.
        Err(e) if is_refused(&e) => crate::fail(&e.to_string()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod template_tests;
#[cfg(test)]
mod tests;
