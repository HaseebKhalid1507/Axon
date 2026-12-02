//! The backend seam: what generation and chat need from a language model.
//!
//! `generate` and `chat::Chat` are generic over `Lm`: the CPU model
//! (`model::Qwen2`), the GPU one (`cuda::qwen2::CudaQwen2`) and the two
//! split across devices (`hybrid::HybridQwen2`) implement the same calls.
//! The CLI holds one in a `Backend`, which dispatches each call to the one
//! inside (one match per token; the CPU's results are the same bits as
//! calling it directly).

use crate::constrain::TokenMask;
use crate::cuda::qwen2::pipeline::{PipelineCache, PipelineQwen2};
use crate::cuda::qwen2::slots::CudaPool;
use crate::cuda::qwen2::{CacheKv, CudaCache, CudaQwen2};
use crate::cuda::{Gpu, Kernels, Module};
use crate::gguf::Model;
use crate::hybrid::{HybridCache, HybridQwen2, Placement};
use crate::kv::KvType;
use crate::model::{KvCache, Qwen2};
use crate::moe::{MoeCache, MoePool, MoeQwen3};
use crate::numerics::Numerics;
use crate::sample::{self, Cand, CandSpec};

/// 0..n in chunks of pb (the last shorter).
pub fn chunk_ranges(n: usize, pb: usize) -> Vec<std::ops::Range<usize>> {
    (0..n)
        .step_by(pb.max(1))
        .map(|s| s..(s + pb).min(n))
        .collect()
}

/// Seals `Lm`: only the crate's models implement it, so a method added to
/// it is not a breaking change (#118).
mod sealed {
    pub trait Sealed {}
}
pub(crate) use sealed::Sealed;

/// A causal language model with a KV cache of its own type. Positions are
/// absolute: `pos` is the cache slot the token goes in; tokens before it
/// must already be in the cache. Sealed: implemented by the crate's
/// models (`Backend` among them), not by other crates.
///
/// ```compile_fail,E0277
/// struct Mine;
/// impl axon::Lm for Mine {
///     type Cache = ();
///     fn vocab(&self) -> usize { 0 }
///     fn new_cache(&self, _: usize) {}
///     fn forward(&self, _: u32, _: usize, _: &mut ()) -> Vec<f32> { Vec::new() }
///     fn feed_batch(&self, _: &[u32], _: usize, _: &mut ()) {}
///     fn verify_argmax(&self, _: &[u32], _: usize, _: &mut ()) -> Vec<u32> { Vec::new() }
/// }
/// ```
pub trait Lm: Sealed {
    /// Keys and values of past positions (on the model's device).
    type Cache;

    /// Logits per position.
    fn vocab(&self) -> usize;

    /// A cache for positions 0..max_ctx.
    fn new_cache(&self, max_ctx: usize) -> Self::Cache;

    /// Run `token` at `pos`; its logits (len `vocab()`).
    fn forward(&self, token: u32, pos: usize, cache: &mut Self::Cache) -> Vec<f32>;

    /// `crate::argmax(&self.forward(..))`: the greedy pick after `token`.
    /// Backends that keep logits off the host (a GPU) override it to return
    /// the index alone instead of copying `vocab()` floats every token; an
    /// override must pick the same index, ties included.
    fn forward_argmax(&self, token: u32, pos: usize, cache: &mut Self::Cache) -> u32 {
        crate::argmax(&self.forward(token, pos, cache))
    }

    /// Run `tokens[b]` at `start + b` for the cache only (prefill).
    fn feed_batch(&self, tokens: &[u32], start: usize, cache: &mut Self::Cache);

    /// Whether one-token steps (`forward`, `forward_argmax`) may take a
    /// path `verify_argmax` never takes, so their picks can differ: a
    /// CPU/GPU split built with AXON_STREAM_DECODE=1 streams decode steps,
    /// verify passes never stream. Drafting is then not lossless, and
    /// `generate` refuses `max_draft > 0`. Default: no.
    fn decode_streams(&self) -> bool {
        false
    }

    /// The greedy pick after each `tokens[b]` at `start + b`, as
    /// `forward_argmax` on each in order would give (speculative verify).
    fn verify_argmax(&self, tokens: &[u32], start: usize, cache: &mut Self::Cache) -> Vec<u32>;

    /// Prompt tokens per `feed_batch` call that suit this backend (callers
    /// may pass any size: results don't depend on the batching).
    fn prefill_batch(&self) -> usize {
        crate::PREFILL_BATCH
    }

    /// How a caller that feeds a prompt in cancellable pieces (serve's
    /// single stream, chat) should cut n tokens fed from `start` into the
    /// cache: ranges of 0..n in order, each one `feed_batch` /
    /// `prefill_logits` call of at most `prefill_batch` tokens. Results
    /// don't depend on it. Default: `prefill_batch`-sized chunks; the GPU
    /// model gives its own passes (`CudaQwen2::prompt_passes`: sized to the
    /// GEMM waves, AXON_WAVE_SPLIT).
    fn prompt_chunks(
        &self,
        n: usize,
        start: usize,
        cache: &Self::Cache,
    ) -> Vec<std::ops::Range<usize>> {
        let _ = (start, cache);
        chunk_ranges(n, self.prefill_batch())
    }

    /// Run `tokens[b]` at `start + b` (non-empty) into the cache; the logits
    /// after the last one: `feed_batch` of all but the last (in
    /// `prefill_batch` chunks) then `forward` of the last, bit for bit.
    /// Backends override it to run the last token inside the final batched
    /// pass (the output head on its row alone) instead of a separate step.
    fn prefill_logits(&self, tokens: &[u32], start: usize, cache: &mut Self::Cache) -> Vec<f32> {
        let (&last, rest) = tokens.split_last().expect("prefill_logits: no tokens");
        let pb = self.prefill_batch();
        for (i, b) in rest.chunks(pb).enumerate() {
            self.feed_batch(b, start + i * pb, cache);
        }
        self.forward(last, start + rest.len(), cache)
    }

    // Hidden until the sampler is public (#118 item 8): `Cand` and
    // `CandSpec` are crate types, so these two are not 0.1 API.
    #[doc(hidden)]
    /// Run `token` at `pos`; the sampling candidates of its logits,
    /// `sample::cands` (repeat penalty over the tail of `recent`, which ends
    /// with `token`, then the `spec.k` best, best first). Backends that keep
    /// logits off the host (a GPU) override it to select on the device; an
    /// override must give the same candidates for the same logits.
    fn forward_cands(
        &self,
        token: u32,
        pos: usize,
        cache: &mut Self::Cache,
        spec: &CandSpec,
        recent: &[u32],
    ) -> Vec<Cand> {
        let mut l = self.forward(token, pos, cache);
        sample::cands(&mut l, spec, recent)
    }

    // Hidden with `forward_cands` (#118 item 8).
    #[doc(hidden)]
    /// `forward_cands` on each `tokens[b]` at `start + b` in order
    /// (speculative verify): `recent` ends with `tokens`, and row b's
    /// penalty window ends at `tokens[b]`.
    fn verify_cands(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut Self::Cache,
        spec: &CandSpec,
        recent: &[u32],
    ) -> Vec<Vec<Cand>> {
        let (nb, n) = (tokens.len(), recent.len());
        assert!(
            n >= nb && recent[n - nb..] == *tokens,
            "recent must end with tokens"
        );
        (0..nb)
            .map(|b| {
                self.forward_cands(tokens[b], start + b, cache, spec, &recent[..n - nb + b + 1])
            })
            .collect()
    }

    // Hidden with `forward_cands` (#118 item 8): `TokenMask` is a crate type.
    #[doc(hidden)]
    /// `forward_cands` restricted to the tokens `mask` allows (constrained
    /// decoding): `sample::cands_masked` of the logits, the `spec.k` best
    /// allowed tokens. Backends that keep logits off the host override it
    /// to select on the device and keep the allowed ones, falling back to
    /// the row's logits (still on the device) when the device's best hold
    /// too few allowed tokens (`sample::masked_prefix`); an override must
    /// give the same candidates for the same logits.
    fn forward_cands_masked(
        &self,
        token: u32,
        pos: usize,
        cache: &mut Self::Cache,
        spec: &CandSpec,
        recent: &[u32],
        mask: &TokenMask,
    ) -> Vec<Cand> {
        let mut l = self.forward(token, pos, cache);
        sample::cands_masked(&mut l, spec, recent, mask)
    }

    // Hidden with `forward_cands` (#118 item 8).
    #[doc(hidden)]
    /// `verify_cands` with a mask per row (None: the row's `forward_cands`,
    /// Some: its `forward_cands_masked`), as those on each `tokens[b]` in
    /// order would give. The default runs them in order, one step per row:
    /// a constrained draft is then no faster than none. The CPU and CUDA
    /// models override it with their batched pass, the pipeline and the
    /// CPU/GPU split with `verify_masked_via`. TODO (#259's PR B): MoE
    /// keeps the default, correct but one step per row.
    fn verify_cands_masked(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut Self::Cache,
        spec: &CandSpec,
        recent: &[u32],
        masks: &[Option<&TokenMask>],
    ) -> Vec<Vec<Cand>> {
        let (nb, n) = (tokens.len(), recent.len());
        assert!(
            n >= nb && recent[n - nb..] == *tokens,
            "recent must end with tokens"
        );
        assert_eq!(masks.len(), nb, "a mask (or None) per row");
        (0..nb)
            .map(|b| {
                let r = &recent[..n - nb + b + 1];
                match masks[b] {
                    None => self.forward_cands(tokens[b], start + b, cache, spec, r),
                    Some(m) => self.forward_cands_masked(tokens[b], start + b, cache, spec, r, m),
                }
            })
            .collect()
    }
}

/// One token of a multi-sequence step (`BatchLm::step`): `token` at
/// position `pos` of the sequence in pool slot `slot`.
#[derive(Clone, Copy, Debug)]
pub struct SeqRow<'a> {
    pub token: u32,
    pub pos: usize,
    pub slot: usize,
    pub head: RowHead<'a>,
}

/// What a row of a step returns.
#[derive(Clone, Copy, Debug)]
pub enum RowHead<'a> {
    /// `forward_argmax`'s pick.
    Argmax,
    /// `forward_cands`'s candidates; `recent` ends with the row's token.
    /// With a `mask`: `forward_cands_masked`'s (constrained decoding).
    Sample {
        spec: CandSpec,
        recent: &'a [u32],
        mask: Option<&'a TokenMask>,
    },
}

/// A row's result, per its `RowHead`.
#[derive(Clone, Debug, PartialEq)]
pub enum RowOut {
    Pick(u32),
    Cands(Vec<Cand>),
}

/// Why a step failed.
#[derive(Clone, Debug, PartialEq)]
pub enum StepError {
    /// The rows were refused before any work ran (nothing changed): the
    /// requests in them fail, the backend is fine.
    Input(String),
    /// The device failed partway (CUDA errors are sticky).
    Device(String),
}

/// A backend that runs many sequences at once (`axon serve`'s continuous
/// batching): a pool of slots, each a sequence's cache of up to `ctx`
/// positions, and steps of one row per token of any slots. Every row's
/// cache rows and result are bit for bit what the `Lm` calls on one
/// sequence give (`forward_argmax`, `forward_cands`, `feed_batch`), whatever
/// else is in the step. Fallible: a server answers an error rather than
/// panicking.
pub trait BatchLm: Lm {
    type Pool;

    /// A pool of `slots` sequences of up to `ctx` positions each, or why
    /// there is none (no room, or a backend without one).
    fn new_pool(&self, slots: usize, ctx: usize) -> Result<Self::Pool, String>;

    /// A paged pool (specs r11) of `pages` KV pages for up to `slots`
    /// sequences of up to `ctx` positions each.
    fn new_pool_paged(&self, slots: usize, ctx: usize, pages: usize) -> Result<Self::Pool, String>;

    /// `feed_batch` into slot `slot`: `tokens[b]` at `start + b`.
    fn feed_slot(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String>;

    /// One pass over `rows` (a slot's rows in ascending positions, each with
    /// its slot's earlier positions already in it, or earlier in `rows`):
    /// each row's keys and values into its slot, and its result.
    fn step(&self, pool: &mut Self::Pool, rows: &[SeqRow]) -> Result<Vec<RowOut>, StepError>;

    /// A cache whose rows are slot `slot`'s (the same memory): what the
    /// `Lm` calls write there, the slot holds, and `adopt` of it into that
    /// slot copies nothing.
    fn slot_cache(&self, pool: &Self::Pool, slot: usize) -> Result<Self::Cache, String>;

    /// Point `cache`, a `slot_cache` of `pool`, at slot `slot` instead.
    fn move_slot_cache(
        &self,
        pool: &Self::Pool,
        cache: &mut Self::Cache,
        slot: usize,
    ) -> Result<(), String>;

    /// Copy positions 0..n of `cache` into slot `slot`.
    fn adopt(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        cache: &Self::Cache,
        n: usize,
    ) -> Result<(), String>;

    /// Most tokens one of `feed_slot`'s passes takes: a longer feed is
    /// split into equal passes of at most this many.
    fn pass_max(&self, pool: &Self::Pool) -> usize;

    /// KV pages for slot `slot`'s positions 0..hi (a paged pool, specs
    /// r11): Ok(0) once it holds them, or how many pages are short (nothing
    /// taken). `feed_slot` and `step` take them themselves; the `Lm` calls
    /// on a `slot_cache` don't (infallible), so whoever runs those reserves
    /// the positions they write first. A plain pool: Ok(0).
    fn reserve(&self, pool: &mut Self::Pool, slot: usize, hi: usize) -> Result<usize, String>;

    /// Slot `slot` keeps the pages of positions 0..lo; the rest are free.
    fn release(&self, pool: &mut Self::Pool, slot: usize, lo: usize) -> Result<(), String>;

    /// The pool's pages (None: plain, every slot its ctx rows).
    fn pages(&self, pool: &Self::Pool) -> Option<PoolPages>;

    /// Slot `slot`'s page ids, in position order (plain: none). Shared
    /// prefixes index them; a RAM tier copies them out.
    fn slot_pages(&self, pool: &Self::Pool, slot: usize) -> Vec<u32>;

    /// Shared prefixes (docs/design/shared-prefix-pages.md): append `pages`, live
    /// pages of the same prefix tokens (another slot's, or the prefix
    /// index's), to slot `slot`'s, as its next positions: they hold the
    /// bytes it would write there (the bit-identity contract), and are read
    /// only to it. Err for a plain pool, a page that isn't live, or past
    /// the slot's cap (nothing changed).
    fn map_pages(&self, pool: &mut Self::Pool, slot: usize, pages: &[u32]) -> Result<(), String>;

    /// Shared prefixes: for each `(i, page)` of `swaps`, slot `slot`'s
    /// `i`th page becomes `page`, a live page (another slot's, or the
    /// prefix index's) holding the bytes the slot's page does (the same
    /// block after the same prefix), read only to it; the page it had
    /// leaves it (free if nothing else holds it). Err for a plain pool, a
    /// page that isn't live or that the slot would hold twice, or a slot
    /// without an `i`th page (nothing changed).
    fn replace_pages(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        swaps: &[(usize, u32)],
    ) -> Result<(), String>;

    /// The prefix index holds `page` (a slot's): kept, immutable, after the
    /// last slot releases it, until `unpin_page`.
    fn pin_page(&self, pool: &mut Self::Pool, page: u32) -> Result<(), String>;

    /// `pin_page` undone: the page frees once no slot holds it.
    fn unpin_page(&self, pool: &mut Self::Pool, page: u32) -> Result<(), String>;

    /// Debug builds: whether pages `a` and `b` hold the same bytes
    /// (two writers of one prefix block: they must).
    #[cfg(debug_assertions)]
    fn same_page_bytes(&self, pool: &Self::Pool, a: u32, b: u32) -> Result<bool, String>;

    /// Tests and debug builds: page `page`'s holders, (slots holding it,
    /// whether the prefix index pins it); None for a plain pool or a page
    /// past it. The leak check C3 runs after each step (the index's holds
    /// of a page == its refs, docs/design/shared-prefix-pages.md §3.6).
    #[cfg(any(test, debug_assertions))]
    fn page_state(&self, pool: &Self::Pool, page: u32) -> Option<(u32, bool)>;

    /// Pages the slots marked in `busy` hold, each counted once, but those
    /// in `mine` (shared prefixes' admission: what it can't have); None for
    /// a plain pool.
    fn busy_pages(&self, pool: &Self::Pool, busy: &[bool], mine: &[u32]) -> Option<usize>;

    /// Pages slot `slot` alone holds: what releasing it gives up (to the
    /// free list, or the prefix index's warm set); None for a plain pool.
    fn excl_pages(&self, pool: &Self::Pool, slot: usize) -> Option<usize>;

    /// Debug builds: slot `slot` may write positions lo..hi (every page of
    /// them it holds is its alone, unpinned: the immutability rule, E3);
    /// panics if not. The S1 path's writes through a slot view are
    /// checked this way when it gets the slot (`Batch::lend_solo`).
    #[cfg(debug_assertions)]
    fn assert_writable(&self, pool: &Self::Pool, slot: usize, lo: usize, hi: usize);

    /// Debug builds: the pool's page bookkeeping is consistent (each page
    /// in one state, refs == occurrences in slot lists); panics if not.
    #[cfg(debug_assertions)]
    fn check_pages(&self, pool: &Self::Pool);

    /// Lend the pool's batch scratch to `cache` (its `slot_cache`, which
    /// may have none of its own) for the `Lm` calls on it; the pool's
    /// `feed_slot` / `step` wait for `return_scratch`.
    fn lend_scratch(&self, pool: &mut Self::Pool, cache: &mut Self::Cache) -> Result<(), String>;

    /// `lend_scratch` undone.
    fn return_scratch(&self, pool: &mut Self::Pool, cache: &mut Self::Cache) -> Result<(), String>;

    /// Image bytes of one `PAGE`-position page of a slot (the RAM tier's
    /// page, `axon serve --cache-ram`); None: the pool's cache has no image.
    fn page_bytes(&self, _pool: &Self::Pool) -> Option<usize> {
        None
    }

    /// Page-locked host memory for pages (`page_out` / `page_in`), not
    /// zeroed: a page slot is only ever copied from after a copy into it.
    fn host_alloc(&self, _bytes: usize) -> Result<crate::cuda::HostBuf<'static>, String> {
        Err("no host pages on this backend".into())
    }

    /// `host_alloc` from another thread: an allocator to move there, and
    /// its allocations adopted back here (`host_adopt`). None: no pages.
    fn host_allocator(&self) -> Option<crate::cuda::HostAllocator> {
        None
    }

    /// A `host_allocator` allocation of `bytes` at `addr`, as page memory.
    ///
    /// # Safety
    /// As `Gpu::adopt_host`: a live, unowned allocation of this backend's
    /// context, never read before it is written.
    unsafe fn host_adopt(&self, _addr: usize, _bytes: usize) -> crate::cuda::HostBuf<'static> {
        unreachable!("no host pages on this backend")
    }

    /// Enqueue the copy of page `page` of slot `slot` (which holds it) to
    /// `host` at `at`. Ordered before any later work on the pool, so the
    /// page may be released and reused right after.
    fn page_out(
        &self,
        _pool: &Self::Pool,
        _slot: usize,
        _page: usize,
        _host: &mut crate::cuda::HostBuf<'static>,
        _at: usize,
    ) -> Result<(), String> {
        Err("no page images on this backend".into())
    }

    /// `page_out` of the physical page `page` of a paged pool, whichever
    /// slot holds it (page-level eviction); a plain pool: an error. The
    /// page is live: held, or warm in the prefix index (copied out before
    /// `unpin_page` lets it go).
    fn page_out_id(
        &self,
        _pool: &Self::Pool,
        _page: u32,
        _host: &mut crate::cuda::HostBuf<'static>,
        _at: usize,
    ) -> Result<(), String> {
        Err("no page images on this backend".into())
    }

    /// `page_out` the other way: the page's image at `at` in `host` into
    /// slot `slot`'s page `page` (which it holds: `reserve`, and alone: a
    /// mapped or pinned page is read only).
    fn page_in(
        &self,
        _pool: &Self::Pool,
        _slot: usize,
        _page: usize,
        _host: &mut crate::cuda::HostBuf<'static>,
        _at: usize,
    ) -> Result<(), String> {
        Err("no page images on this backend".into())
    }
}

/// A paged pool's pages (`BatchLm::pages`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolPages {
    /// Positions per page.
    pub size: usize,
    pub free: usize,
    pub total: usize,
    /// Pages each slot holds (its own and shared ones).
    pub held: Vec<usize>,
}

impl Sealed for Qwen2<'_> {}
impl Lm for Qwen2<'_> {
    type Cache = KvCache;

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn new_cache(&self, max_ctx: usize) -> KvCache {
        Qwen2::new_cache(self, max_ctx)
    }

    fn forward(&self, token: u32, pos: usize, cache: &mut KvCache) -> Vec<f32> {
        Qwen2::forward(self, token, pos, cache)
    }

    fn feed_batch(&self, tokens: &[u32], start: usize, cache: &mut KvCache) {
        Qwen2::feed_batch(self, tokens, start, cache)
    }

    fn verify_argmax(&self, tokens: &[u32], start: usize, cache: &mut KvCache) -> Vec<u32> {
        Qwen2::verify_argmax(self, tokens, start, cache)
    }

    /// One batched pass (`verify_batch`, the same logits as `forward`).
    fn verify_cands(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut KvCache,
        spec: &CandSpec,
        recent: &[u32],
    ) -> Vec<Vec<Cand>> {
        let (nb, n) = (tokens.len(), recent.len());
        assert!(
            n >= nb && recent[n - nb..] == *tokens,
            "recent must end with tokens"
        );
        self.verify_batch(tokens, start, cache)
            .into_iter()
            .enumerate()
            .map(|(b, mut l)| sample::cands(&mut l, spec, &recent[..n - nb + b + 1]))
            .collect()
    }

    /// One batched pass, as `verify_cands`.
    fn verify_cands_masked(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut KvCache,
        spec: &CandSpec,
        recent: &[u32],
        masks: &[Option<&TokenMask>],
    ) -> Vec<Vec<Cand>> {
        let (nb, n) = (tokens.len(), recent.len());
        assert!(
            n >= nb && recent[n - nb..] == *tokens,
            "recent must end with tokens"
        );
        assert_eq!(masks.len(), nb, "a mask (or None) per row");
        self.verify_batch(tokens, start, cache)
            .into_iter()
            .enumerate()
            .map(|(b, mut l)| {
                let r = &recent[..n - nb + b + 1];
                match masks[b] {
                    None => sample::cands(&mut l, spec, r),
                    Some(m) => sample::cands_masked(&mut l, spec, r, m),
                }
            })
            .collect()
    }
}

/// `Lm::forward_cands_masked` from the backend's own `forward_cands` (its
/// candidates selected on the device): the CAND_MAX best, the allowed ones
/// kept (`sample::masked_prefix`); too few allowed among them, the step
/// runs again at the same position (`forward`: the same KV bits written
/// again, and the logits) and the host selects (`sample::cands_masked`), as
/// the trait's default does. For backends whose cache is KV by position (a
/// step at a position already run is a rewind) and whose `forward_cands`
/// meets its contract (`sample::cands` of the same logits): the default's
/// candidates bit for bit, without copying a logits row to the host for
/// every constrained token.
pub(crate) fn cands_masked_via<M: Lm + ?Sized>(
    net: &M,
    token: u32,
    pos: usize,
    cache: &mut M::Cache,
    spec: &CandSpec,
    recent: &[u32],
    mask: &TokenMask,
) -> Vec<Cand> {
    if spec.k <= sample::CAND_MAX {
        let dev = CandSpec {
            k: sample::CAND_MAX,
            ..*spec
        };
        let c = net.forward_cands(token, pos, cache, &dev, recent);
        if let Some(c) = sample::masked_prefix(&c, spec.k, mask) {
            return c;
        }
        sample::MASK_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut l = net.forward(token, pos, cache);
    sample::cands_masked(&mut l, spec, recent, mask)
}

/// `Lm::verify_cands_masked` from the backend's own batched `verify_cands`
/// (`cands_masked_via`'s terms): one verify at CAND_MAX, an unmasked row
/// keeping its first `spec.k` (sample.cu's and `sample::cands`' best are a
/// prefix of the CAND_MAX best), a masked row the allowed ones; a masked
/// row with too few allowed among them runs its position again (`forward`)
/// for the logits. So a constrained draft keeps the backend's batched
/// verify instead of the default's one step per row.
pub(crate) fn verify_masked_via<M: Lm + ?Sized>(
    net: &M,
    tokens: &[u32],
    start: usize,
    cache: &mut M::Cache,
    spec: &CandSpec,
    recent: &[u32],
    masks: &[Option<&TokenMask>],
) -> Vec<Vec<Cand>> {
    let (nb, n) = (tokens.len(), recent.len());
    assert!(
        n >= nb && recent[n - nb..] == *tokens,
        "recent must end with tokens"
    );
    assert_eq!(masks.len(), nb, "a mask (or None) per row");
    if masks.iter().all(Option::is_none) {
        return net.verify_cands(tokens, start, cache, spec, recent);
    }
    if spec.k > sample::CAND_MAX {
        return (0..nb)
            .map(|b| {
                let r = &recent[..n - nb + b + 1];
                match masks[b] {
                    None => net.forward_cands(tokens[b], start + b, cache, spec, r),
                    Some(m) => cands_masked_via(net, tokens[b], start + b, cache, spec, r, m),
                }
            })
            .collect();
    }
    let dev = CandSpec {
        k: sample::CAND_MAX,
        ..*spec
    };
    let rows = net.verify_cands(tokens, start, cache, &dev, recent);
    assert_eq!(rows.len(), nb, "a row per token");
    rows.into_iter()
        .enumerate()
        .map(|(b, mut c)| {
            let r = &recent[..n - nb + b + 1];
            let Some(m) = masks[b] else {
                c.truncate(spec.k);
                return c;
            };
            sample::masked_prefix(&c, spec.k, m).unwrap_or_else(|| {
                sample::MASK_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut l = net.forward(tokens[b], start + b, cache);
                sample::cands_masked(&mut l, spec, r, m)
            })
        })
        .collect()
}

/// Where `axon gen` / `axon chat` run the model. Non-exhaustive: more
/// devices may come, so a match outside the crate needs a `_` arm.
///
/// ```compile_fail,E0004
/// fn name(d: axon::Device) -> &'static str {
///     match d {
///         axon::Device::Cpu => "cpu",
///         axon::Device::Cuda => "cuda",
///     }
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Device {
    Cpu,
    Cuda,
}

impl Device {
    /// "cpu" or "cuda".
    pub fn parse(s: &str) -> Result<Device, String> {
        match s {
            "cpu" => Ok(Device::Cpu),
            "cuda" => Ok(Device::Cuda),
            _ => Err(format!("unknown device '{s}' (devices: cpu, cuda)")),
        }
    }

    /// $AXON_DEVICE, else the CPU.
    pub fn from_env() -> Result<Device, String> {
        match std::env::var("AXON_DEVICE") {
            Ok(v) => Device::parse(&v).map_err(|e| format!("AXON_DEVICE: {e}")),
            Err(_) => Ok(Device::Cpu),
        }
    }
}

/// The GPUs --gpus named (`set_gpus`), in pipeline order.
static GPUS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();

/// "0,1" (or "1,0", "0,1,2,3"; a device may repeat): device ordinals.
pub fn parse_gpus(s: &str) -> Result<Vec<usize>, String> {
    let v: Vec<usize> = s
        .split(',')
        .map(|d| d.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("GPU ordinals separated by commas (0,1), got '{s}'"))?;
    if v.is_empty() {
        return Err("no GPUs".into());
    }
    Ok(v)
}

/// --gpus: the CUDA devices to run on (`Backend::new`), set once before it.
pub fn set_gpus(v: Vec<usize>) {
    let _ = GPUS.set(v);
}

/// The GPUs to run on: --gpus, else $AXON_GPUS, else None (device 0).
pub fn gpus_setting() -> Result<Option<Vec<usize>>, String> {
    if let Some(v) = GPUS.get() {
        return Ok(Some(v.clone()));
    }
    match std::env::var("AXON_GPUS") {
        Ok(v) => parse_gpus(&v)
            .map(Some)
            .map_err(|e| format!("AXON_GPUS: {e}")),
        Err(_) => Ok(None),
    }
}

/// The CUDA device of the model's output head: the last of --gpus (a
/// pipeline's last stage), else device 0. A draft model goes there.
pub fn head_gpu() -> Result<usize, String> {
    Ok(gpus_setting()?.and_then(|l| l.last().copied()).unwrap_or(0))
}

/// The model on the device the command line picked: the CLI's one `Lm`.
/// Each call is a match away from the backend's own. Opaque: which model
/// runs where (CPU, GPU, a split, a pipeline, mixture-of-experts) is the
/// crate's, so a new kind is not a breaking change, and the models'
/// geometry (which sizes raw device launches) can't be written from
/// outside the crate (#118).
///
/// Outside the crate there is no variant to match on and no field to
/// reach a model through, so this (which compiled in #117) doesn't:
///
/// ```compile_fail,E0599
/// fn f(b: &mut axon::Backend) {
///     if let axon::Backend::Cuda(c) = b {
///         c.vocab = 0;
///     }
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn f(b: &mut axon::Backend) {
///     let _ = &mut b.0;
/// }
/// ```
pub struct Backend<'a>(pub(crate) Inner<'a>, pub(crate) Numerics);

/// What a `Backend` holds.
pub(crate) enum Inner<'a> {
    Cpu(Box<Qwen2<'a>>),
    /// Its `Gpu` and kernel module are leaked: they live as long as the
    /// process, which is as long as the CLI needs them (the weights and
    /// caches are still freed on drop).
    Cuda(Box<CudaQwen2<'static>>),
    /// Split across the CPU and the GPU (leaked as for `Cuda`).
    Hybrid(Box<HybridQwen2<'a, 'static>>),
    /// Layers split across GPUs (--gpus 0,1; leaked as for `Cuda`).
    Pipeline(Box<PipelineQwen2<'static>>),
    /// A mixture-of-experts model: attention on the GPU, experts on the
    /// CPU (leaked as for `Cuda`).
    Moe(Box<MoeQwen3<'a, 'static>>),
}

/// A `Backend`'s KV cache (`Lm::new_cache`): opaque, as `Backend`.
///
/// ```compile_fail,E0616
/// fn f(c: &mut axon::BackendCache) {
///     let _ = &mut c.0;
/// }
/// ```
pub struct BackendCache(pub(crate) CacheInner);

/// What a `BackendCache` holds: the cache of its `Backend`'s `Inner`.
pub(crate) enum CacheInner {
    Cpu(KvCache),
    Cuda(Box<CudaCache<'static>>),
    Hybrid(Box<HybridCache<'static>>),
    Pipeline(Box<PipelineCache<'static>>),
    Moe(Box<MoeCache<'static>>),
}

/// How `Backend::new_capped` places a model beyond `new`'s arguments.
#[derive(Clone, Copy, Debug)]
pub struct Placing {
    /// The context of a CPU/GPU split (and, without `fit`, of everything
    /// but the automatic whole-GPU model): see `new_capped`.
    pub split_ctx: usize,
    /// Leave the GPU model's Q6_K prefill copy to the caller
    /// (`CudaQwen2::make_q6k8_spare`, once serve's caches are made).
    pub defer_q6k8: bool,
    /// A paged KV pool will hold the caches (`axon serve`, specs r11),
    /// placed as main places it with --ctx (`paged_placement`).
    pub paged: bool,
    /// A MoE model's experts resident on the GPU (`--gpu-experts`; None:
    /// $AXON_GPU_EXPERTS, else 0).
    pub gpu_experts: Option<crate::cuda::qwen2::experts::GpuExperts>,
    /// A qwen3moe / gpt-oss model's slot pool, budgeted before its
    /// resident experts (`axon serve --parallel N`, M3a): pages first, then
    /// as many expert layers as `gpu_experts` asks that fit beside them.
    /// None: one cache of the context, then the experts (main's rule).
    pub pool: Option<PoolAsk>,
    /// The numerics mode (`--numerics`; `crate::numerics`): fast mode's
    /// kernel modules compile with `cuda::FAST_DEFINE`.
    pub numerics: Numerics,
}

/// The slot pool a MoE model's placement makes room for (`Placing::pool`):
/// `slots` sequences over `pages` KV pages (None: one context's worth,
/// `pages_at`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolAsk {
    pub slots: usize,
    pub pages: Option<usize>,
}

impl PoolAsk {
    /// The pages asked for with slots of `ctx` positions: `pages`, else
    /// one context's (`ctx` / 64, rounded up: the pages of one cache of
    /// the context, so a pool takes the VRAM main's one cache takes), at
    /// most a page for every position of every slot.
    pub fn pages_at(&self, ctx: usize) -> usize {
        let per = ctx.div_ceil(crate::kvsave::PAGE);
        self.pages
            .unwrap_or(per)
            .min(self.slots.saturating_mul(per))
    }
}

/// The shortest cache a paged serve keeps the whole model on the GPU for
/// when no --ctx was given.
pub const PAGED_FLOOR: usize = 8192;

/// Where a paged serve's model goes, placed automatically, with `free`
/// bytes of VRAM and `whole(c)` the whole model with one c-token cache.
#[derive(Debug, PartialEq, Eq)]
pub enum PagedPlace {
    /// Every layer on the GPU, the cache planned at the longest that fits
    /// (no --ctx: the context may be shorter than trained, as main's fit).
    WholeShrunk,
    /// main's rule (`choose_placement`), with this much VRAM: the same
    /// placement main makes (every layer on the GPU whenever one cache of
    /// the context fits; an explicit --ctx is never shortened). If the
    /// pages then hold less than one full --ctx sequence, serve takes
    /// main's plain plan (`serve::paged_plan`).
    Main { free: u64 },
}

/// `PagedPlace` of a model: with --ctx (`!fit`) main's rule as is (a
/// margin for the pool here cost the 14B at --ctx 16384 five layers on the
/// CPU where main keeps all: 1018-044243-ceb5); without, the whole model
/// on the GPU if it fits beside a `PAGED_FLOOR`-token cache (the pool's
/// pages then cap the context).
pub fn paged_placement(
    free: u64,
    max_ctx: usize,
    fit: bool,
    whole: impl Fn(usize) -> u64,
) -> PagedPlace {
    if fit && whole(max_ctx) > free && whole(PAGED_FLOOR.min(max_ctx)) <= free {
        return PagedPlace::WholeShrunk;
    }
    PagedPlace::Main { free }
}

impl Placing {
    /// `new`'s: max_ctx everywhere, the Q6_K copy made with the model.
    pub fn of(max_ctx: usize) -> Placing {
        Placing {
            split_ctx: max_ctx,
            defer_q6k8: false,
            paged: false,
            gpu_experts: None,
            pool: None,
            numerics: Numerics::Exact,
        }
    }
}

/// How `Backend::new` places a model: device, context, GPU layers, KV type,
/// fit, numerics mode. Build it from `BackendOptions::default()` with the setters, each
/// returning the options:
///
/// ```no_run
/// use axon::{Backend, BackendOptions, Device, KvType};
/// let model = axon::load("models/qwen2.5-0.5b-instruct-q4_k_m.gguf", Device::Cuda)?;
/// let o = BackendOptions::default().device(Device::Cuda).max_ctx(8192).kv(KvType::Q8);
/// let net = Backend::new(&model, o)?;
/// # Ok::<(), String>(())
/// ```
///
/// Non-exhaustive, with private fields: options are added (#118 item 2:
/// the engine settings still read from the environment) without breaking
/// callers.
///
/// Outside the crate it is built only through `default()` and the setters:
///
/// ```compile_fail,E0639
/// let o = axon::BackendOptions {
///     device: axon::Device::Cpu,
///     max_ctx: 4096,
///     gpu_layers: None,
///     kv: axon::KvType::F16,
///     fit: false,
///     numerics: axon::Numerics::Exact,
/// };
/// ```
///
/// and its fields aren't readable:
///
/// ```compile_fail,E0616
/// let o = axon::BackendOptions::default();
/// let _ = o.max_ctx;
/// ```
// Not `Copy` or `Eq`: options to come (#118 item 2) include lists
// (AXON_GPUS, AXON_PP_CUTS) and may include floats, and dropping a derive
// later would be a breaking change.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[must_use]
pub struct BackendOptions {
    pub(crate) device: Device,
    pub(crate) max_ctx: usize,
    pub(crate) gpu_layers: Option<usize>,
    pub(crate) kv: KvType,
    pub(crate) fit: bool,
    pub(crate) numerics: Numerics,
}

impl Default for BackendOptions {
    /// The CPU, a 4096-token context (flat, not model-derived: see
    /// `max_ctx`), no layer split, f16 KV, no fit, exact numerics.
    fn default() -> BackendOptions {
        BackendOptions {
            device: Device::Cpu,
            max_ctx: 4096,
            gpu_layers: None,
            kv: KvType::F16,
            fit: false,
            numerics: Numerics::Exact,
        }
    }
}

impl BackendOptions {
    /// Where the model runs (default: the CPU).
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn device(mut self, device: Device) -> BackendOptions {
        self.device = device;
        self
    }

    /// Room for a `max_ctx`-token cache (default 4096): what the GPU's
    /// memory is planned for, and the most `Lm::new_cache` should be asked
    /// for (`Backend::ctx` says what was planned). On the CPU it plans
    /// nothing. The default is a flat 4096, not the CLI's choice (`axon
    /// chat` / `serve` take the model's trained context, at most 8192, or
    /// what fits): set it from the model (`Model::ctx_len`) and your use.
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn max_ctx(mut self, max_ctx: usize) -> BackendOptions {
        self.max_ctx = max_ctx;
        self
    }

    /// On CUDA, a CPU/GPU split: the last g layers on the GPU (`g` or
    /// `Some(g)`); g >= the layer count is the whole GPU model; None
    /// (the default) places it automatically (`Backend::new`). Some(0) is
    /// an error: that's `Device::Cpu`.
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn gpu_layers(mut self, g: impl Into<Option<usize>>) -> BackendOptions {
        self.gpu_layers = g.into();
        self
    }

    /// The KV cache type (default f16; q8 is CUDA-only; f32 is the CPU's
    /// and process-wide, see `KvType::F32`).
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn kv(mut self, kv: KvType) -> BackendOptions {
        self.kv = kv;
        self
    }

    /// Placed automatically on CUDA, whether a shorter all-GPU context may
    /// win over a CPU/GPU split (default no; `Backend::new`).
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn fit(mut self, fit: bool) -> BackendOptions {
        self.fit = fit;
        self
    }

    /// The numerics mode (default `Numerics::Exact`: decode == batched
    /// prefill == verify, bit for bit). `Numerics::Fast` may run kernels
    /// that change the float order (graded against exact, not equal) and
    /// has its own identity; no backend has a fast kernel yet, so today it
    /// runs the exact kernels under the fast identity
    /// (docs/design/determinism-modes.md).
    #[must_use = "the setters return the new options (they don't change `self` in place)"]
    pub fn numerics(mut self, n: Numerics) -> BackendOptions {
        self.numerics = n;
        self
    }
}

impl<'a> Backend<'a> {
    /// The model of `m`, placed as `o` says: on `o.device`, with room for
    /// a `max_ctx`-token cache of type `kv` (checked up front on the GPU).
    /// On CUDA, `gpu_layers` Some(g) splits the model, the last g layers on
    /// the GPU (`HybridQwen2`, its GPU half's cache of type `kv`, the CPU
    /// half's f16, or f32 for `KvType::F32`; process-wide), or with g >=
    /// n_layers is the GPU model;
    /// None puts it all on the GPU if it fits, else as many of the last
    /// layers as fit with a max_ctx cache of type `kv`
    /// (`hybrid::auto_gpu_layers`, told on stderr), but with `fit` a
    /// shorter all-GPU context (`ctx`) may win over the split
    /// (`hybrid::choose_placement` says when). Err says why CUDA can't
    /// be used, or that the CPU has no q8 cache, or names an engine variable
    /// with a value Axon can't use (AXON_SIMD, AXON_DECODE_ROWS,
    /// AXON_PREFETCH; `load` checks them too). Some(0) is not a split: the
    /// CLI maps it to `Device::Cpu` before loading (a GPU model maps the
    /// file, a CPU one copies it only if it reads matrices in place).
    pub fn new(m: &'a Model, o: BackendOptions) -> Result<Backend<'a>, String> {
        Self::new_capped(
            m,
            o.device,
            o.max_ctx,
            o.gpu_layers,
            o.kv,
            o.fit,
            Placing {
                numerics: o.numerics,
                ..Placing::of(o.max_ctx)
            },
        )
    }

    /// The numerics mode it was made in (`BackendOptions::numerics`).
    pub fn numerics(&self) -> Numerics {
        self.1
    }

    /// Whether it runs any fast-set kernel. False in `Numerics::Exact`;
    /// in `Numerics::Fast`, false means it runs exact mode's kernels under
    /// fast mode's identity, which is every backend today: no fast kernel
    /// exists yet (docs/design/determinism-modes.md). An embedder can tell
    /// from it whether fast mode is still exact's bits on this backend.
    pub fn fast_kernels(&self) -> bool {
        crate::numerics::fast_kernels(self)
    }

    /// `Backend(inner, num)`, checked in debug builds: each of its GPU
    /// models runs the kernel module of mode `num` (`Module::fast`), so a
    /// fast module never sits under an exact identity, nor an exact one
    /// under a fast identity's kvsave key.
    pub(crate) fn of(inner: Inner<'a>, num: Numerics) -> Backend<'a> {
        let b = Backend(inner, num);
        debug_assert!(
            b.gpu_nets()
                .iter()
                .all(|n| n.fast() == (num == Numerics::Fast)),
            "a {num} backend over another mode's kernel module"
        );
        b
    }

    /// Its GPU models: the whole model, a split's or a MoE's GPU half, a
    /// pipeline's stages; none on the CPU.
    pub(crate) fn gpu_nets(&self) -> Vec<&CudaQwen2<'static>> {
        match &self.0 {
            Inner::Cpu(_) => Vec::new(),
            Inner::Cuda(n) => vec![&**n],
            Inner::Hybrid(n) => n.gpu_net().into_iter().collect(),
            Inner::Pipeline(n) => n.stages(),
            Inner::Moe(n) => vec![n.gpu_net()],
        }
    }

    /// Fast-set kernel launches on its GPU models so far
    /// (`CudaQwen2::fast_launched`): the fast-vs-exact gate's proof that a
    /// fast kernel ran in the arm it grades. 0 on the CPU (no fast kernel).
    #[cfg_attr(not(test), allow(dead_code))] // the gate reads it
    pub(crate) fn fast_launches(&self) -> u64 {
        self.gpu_nets().iter().map(|n| n.fast_launches()).sum()
    }

    /// `new`, as `p` says (`axon serve`'s default: `Placing`). With
    /// p.split_ctx < max_ctx and `fit`, the whole model on the GPU (placed
    /// automatically, every layer by --gpu-layers, or a multi-GPU
    /// pipeline) gets the longest context up to max_ctx that fits (a
    /// pipeline at least `KEEP_CTX_FLOOR`, else split_ctx); a CPU/GPU split
    /// (automatic or --gpu-layers) gets split_ctx.
    pub(crate) fn new_capped(
        m: &'a Model,
        device: Device,
        max_ctx: usize,
        gpu_layers: Option<usize>,
        kv: KvType,
        fit: bool,
        p: Placing,
    ) -> Result<Backend<'a>, String> {
        // A bad AXON_SIMD / AXON_DECODE_ROWS / AXON_PREFETCH is this call's
        // error, not a panic in a later forward pass.
        crate::quant::env_check()?;
        let split_ctx = p.split_ctx;
        let num = p.numerics;
        let long = fit && split_ctx < max_ctx;
        // `kv` is the whole KV choice: this reads no AXON_KV (the CLI parses
        // it and passes the type it names; an embedder passes its own). The
        // CPU caches' f16/f32 choice is process-wide (kv::use_f32, fixed at
        // the first cache): `kv` F32 fixes it f32, F16/Q8 f16, and a type
        // that conflicts with an earlier Backend's is an error.
        let want_f32 = kv == KvType::F32;
        crate::kv::set_f32(want_f32);
        if crate::kv::use_f32() != want_f32 {
            return Err(format!(
                "the {} KV cache: this process already makes {} caches (chosen once, at the first one)",
                if want_f32 { "f32" } else { "f16" },
                if want_f32 { "f16" } else { "f32" },
            ));
        }
        if device == Device::Cpu {
            // The CPU's f16/f32 choice: `kv`, fixed above (kv::use_f32).
            if kv == KvType::Q8 {
                return Err("the q8 KV cache is cuda-only (--device cuda)".into());
            }
            crate::model::moe_check_ram(m, true)?;
            // The KV floor is what's refused; a full cache that wouldn't
            // fit is a warning (`check_ram_dense`). With the context left
            // to fit (serve: `cpu_ctx` sizes it to the RAM) no warning.
            let ctx = match fit {
                true => max_ctx.min(crate::DEFAULT_CHAT_CTX),
                false => max_ctx,
            };
            if let Some(warn) = crate::model::check_ram_dense(m, ctx, num)? {
                eprintln!("axon: {warn}");
            }
            return Ok(Backend::of(Inner::Cpu(Box::new(Qwen2::new(m))), num));
        }
        if gpu_layers == Some(0) {
            return Err("--gpu-layers 0 is --device cpu".into());
        }
        if let Some(e) = crate::safetensors::gpu_refusal(m) {
            return Err(e);
        }
        // f32 isn't offered on the GPU: f16 there (as always).
        let ckv = match kv {
            KvType::Q8 => CacheKv::Q8 { group: 0 },
            _ => CacheKv::F16,
        };
        let gpus = gpus_setting()?;
        if let Some(list) = gpus.as_deref().filter(|l| l.len() > 1) {
            if gpu_layers.is_some() {
                return Err(
                    "--gpus (or AXON_GPUS) with more than one GPU runs every layer on \
                            them: drop --gpu-layers (or unset AXON_GPU_LAYERS)"
                        .into(),
                );
            }
            return Self::pipeline(
                m,
                list,
                if long { max_ctx } else { split_ctx },
                split_ctx,
                ckv,
                num,
            );
        }
        let ordinal = gpus.map_or(0, |l| l[0]);
        if crate::model::is_moe(m) {
            return Self::moe(
                m,
                ordinal,
                gpu_layers,
                if long { max_ctx } else { split_ctx },
                ckv,
                fit,
                !p.defer_q6k8,
                p.gpu_experts,
                p.pool,
                num,
            );
        }
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open_device(ordinal)?));
        let module: &'static Module<'static> =
            Box::leak(Box::new(Kernels::module_for_mode(gpu, m, num)?));
        let whole_gpu = |ctx: usize, fit: bool| {
            CudaQwen2::with_kv_q6k8(gpu, module, m, ctx, ckv, fit, !p.defer_q6k8)
                .map(|n| Backend::of(Inner::Cuda(Box::new(n)), num))
        };
        let auto = gpu_layers.is_none();
        let stream = crate::hybrid::stream_setting();
        let g = match gpu_layers {
            // Every layer: the GPU model (same weights, cache and VRAM as a
            // split with no CPU half, and its own sampling paths).
            Some(g) => {
                let n = crate::hybrid::block_count(m)?;
                if g >= n {
                    // As all of it placed automatically (-ngl 999).
                    let (c, f) = if long {
                        (max_ctx, true)
                    } else {
                        (split_ctx, false)
                    };
                    return whole_gpu(c, f).map_err(|e| {
                        format!("{g}/{n} layers on the GPU: {e}, or fewer --gpu-layers")
                    });
                }
                g
            }
            None => {
                let mut free = gpu.info()?.free_bytes;
                let whole = CudaQwen2::vram_curve(gpu, module, m, ckv)?;
                if p.paged {
                    match paged_placement(free, max_ctx, fit, &whole) {
                        PagedPlace::WholeShrunk => return whole_gpu(max_ctx, true),
                        PagedPlace::Main { free: f } => free = f,
                    }
                }
                // A streaming split's VRAM (its bigger batch scratch and the
                // stream reserve) is what the split option is weighed by.
                let split =
                    || crate::hybrid::auto_gpu_layers(gpu, module, m, split_ctx, ckv, free, stream);
                match crate::hybrid::choose_placement(free, max_ctx, fit, whole, split)? {
                    Placement::Gpu { ctx } => return whole_gpu(ctx, false),
                    Placement::Split {
                        gpu_layers,
                        gpu_ctx,
                    } => {
                        if let Some(c) = gpu_ctx {
                            eprintln!(
                                "axon: the whole model fits in GPU memory only with a {c}-token \
                                 context; splitting it to keep {split_ctx} (--ctx {c} for all of it \
                                 on the GPU, faster; --gpu-layers N to choose the split{})",
                                if ckv == CacheKv::F16 {
                                    "; --kv q8 halves the KV cache"
                                } else {
                                    ""
                                }
                            );
                        }
                        gpu_layers
                    }
                    // with_kv's error says what it needs (or, if memory
                    // was freed meanwhile, it fits).
                    Placement::Nowhere => {
                        return whole_gpu(max_ctx, fit)
                            .map_err(|e| format!("{e}; not even one layer fits"));
                    }
                }
            }
        };
        let h =
            HybridQwen2::new_with_stream(Some((gpu, module)), m, split_ctx, g, ckv, stream, auto)?;
        eprintln!("split:       {}", h.describe(split_ctx));
        Ok(Backend::of(Inner::Hybrid(Box::new(h)), num))
    }

    /// A qwen3moe model on GPU `ordinal`: attention, routers and head there
    /// (a `max_ctx` cache of type `kv`, shorter with `fit` if need be), the
    /// experts on the CPU. There's no layer split: --gpu-layers below the
    /// layer count is refused. `q6k8`: make the Q6_K prefill copy now
    /// (`Placing::defer_q6k8` off), as the whole-GPU model.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        m: &'a Model,
        ordinal: usize,
        gpu_layers: Option<usize>,
        max_ctx: usize,
        kv: CacheKv,
        fit: bool,
        q6k8: bool,
        gpu_experts: Option<crate::cuda::qwen2::experts::GpuExperts>,
        pool: Option<PoolAsk>,
        num: Numerics,
    ) -> Result<Backend<'a>, String> {
        let n = crate::hybrid::block_count(m)?;
        if gpu_layers.is_some_and(|g| g < n) {
            return Err(format!(
                "{}: a mixture-of-experts model doesn't split by layers (--gpu-layers): its \
                 attention runs on the GPU and its experts on the CPU",
                m.arch
            ));
        }
        let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open_device(ordinal)?));
        let module: &'static Module<'static> =
            Box::leak(Box::new(Kernels::module_for_mode(gpu, m, num)?));
        let router: &'static Module<'static> =
            Box::leak(Box::new(Kernels::moe_module_for_mode(gpu, m, num)?));
        let want = match gpu_experts {
            Some(w) => w,
            None => crate::cuda::qwen2::experts::GpuExperts::from_env()?,
        };
        let n = MoeQwen3::new_placed(gpu, module, router, m, max_ctx, kv, fit, q6k8, want, pool)?;
        eprintln!("moe:         {}, kv {}", n.describe(n.ctx), n.kv_name());
        Ok(Backend::of(Inner::Moe(Box::new(n)), num))
    }

    /// The model's layers over the GPUs `ordinals` (in order), a
    /// `max_ctx`-token cache of type `kv` (`PipelineQwen2::new`: an even
    /// split if it fits; AXON_PP_CUTS sets it), told on stderr. With
    /// max_ctx > split_ctx, the longest context up to max_ctx that fits,
    /// if at least `KEEP_CTX_FLOOR` (`PipelineQwen2::fit_ctx`), else
    /// split_ctx.
    fn pipeline(
        m: &Model,
        ordinals: &[usize],
        max_ctx: usize,
        split_ctx: usize,
        kv: CacheKv,
        num: Numerics,
    ) -> Result<Backend<'a>, String> {
        let mut devs = Vec::with_capacity(ordinals.len());
        for &o in ordinals {
            let gpu: &'static Gpu = Box::leak(Box::new(Gpu::open_device(o)?));
            let module: &'static Module<'static> =
                Box::leak(Box::new(Kernels::module_for_mode(gpu, m, num)?));
            devs.push((gpu, module));
        }
        let floor = crate::hybrid::KEEP_CTX_FLOOR.min(max_ctx);
        let ctx = match max_ctx > split_ctx {
            true => PipelineQwen2::fit_ctx(&devs, m, max_ctx, floor, kv)?.unwrap_or(split_ctx),
            false => max_ctx,
        };
        let p = PipelineQwen2::new(&devs, m, ctx, kv, None)?;
        eprintln!("pipeline:    {}", p.describe(ctx));
        Ok(Backend::of(Inner::Pipeline(Box::new(p)), num))
    }

    /// The context the cache was planned for: the GPU's, the split's or
    /// the pipeline's own (max_ctx, or less with `fit`, or `Placing`'s
    /// split_ctx); the CPU's is max_ctx (it plans nothing).
    pub fn ctx(&self, max_ctx: usize) -> usize {
        match &self.0 {
            Inner::Cpu(_) => max_ctx,
            Inner::Cuda(n) => n.ctx,
            Inner::Hybrid(n) => n.ctx,
            Inner::Pipeline(n) => n.ctx(),
            Inner::Moe(n) => n.ctx,
        }
    }
}

macro_rules! dispatch {
    ($self:expr, $cache:expr, |$n:ident, $c:ident| $body:expr) => {
        match (&$self.0, &mut $cache.0) {
            (Inner::Cpu($n), CacheInner::Cpu($c)) => {
                let $n = &**$n;
                $body
            }
            (Inner::Cuda($n), CacheInner::Cuda($c)) => {
                let ($n, $c) = (&**$n, &mut **$c);
                $body
            }
            (Inner::Hybrid($n), CacheInner::Hybrid($c)) => {
                let ($n, $c) = (&**$n, &mut **$c);
                $body
            }
            (Inner::Pipeline($n), CacheInner::Pipeline($c)) => {
                let ($n, $c) = (&**$n, &mut **$c);
                $body
            }
            (Inner::Moe($n), CacheInner::Moe($c)) => {
                let ($n, $c) = (&**$n, &mut **$c);
                $body
            }
            _ => panic!("a cache of another backend"),
        }
    };
}

impl Sealed for Backend<'_> {}
impl Lm for Backend<'_> {
    type Cache = BackendCache;

    fn vocab(&self) -> usize {
        match &self.0 {
            Inner::Cpu(n) => n.vocab(),
            Inner::Cuda(n) => n.vocab(),
            Inner::Hybrid(n) => n.vocab(),
            Inner::Pipeline(n) => n.vocab(),
            Inner::Moe(n) => n.vocab(),
        }
    }

    fn new_cache(&self, max_ctx: usize) -> BackendCache {
        BackendCache(match &self.0 {
            Inner::Cpu(n) => CacheInner::Cpu(Lm::new_cache(&**n, max_ctx)),
            Inner::Cuda(n) => CacheInner::Cuda(Box::new(n.new_cache(max_ctx))),
            Inner::Hybrid(n) => CacheInner::Hybrid(Box::new(n.new_cache(max_ctx))),
            Inner::Pipeline(n) => CacheInner::Pipeline(Box::new(n.new_cache(max_ctx))),
            Inner::Moe(n) => CacheInner::Moe(Box::new(n.new_cache(max_ctx))),
        })
    }

    fn forward(&self, token: u32, pos: usize, cache: &mut BackendCache) -> Vec<f32> {
        dispatch!(self, cache, |n, c| Lm::forward(n, token, pos, c))
    }

    fn forward_argmax(&self, token: u32, pos: usize, cache: &mut BackendCache) -> u32 {
        dispatch!(self, cache, |n, c| n.forward_argmax(token, pos, c))
    }

    fn decode_streams(&self) -> bool {
        matches!(&self.0, Inner::Hybrid(h) if h.decode_streams())
    }

    fn feed_batch(&self, tokens: &[u32], start: usize, cache: &mut BackendCache) {
        dispatch!(self, cache, |n, c| Lm::feed_batch(n, tokens, start, c))
    }

    fn verify_argmax(&self, tokens: &[u32], start: usize, cache: &mut BackendCache) -> Vec<u32> {
        dispatch!(self, cache, |n, c| Lm::verify_argmax(n, tokens, start, c))
    }

    fn forward_cands(
        &self,
        token: u32,
        pos: usize,
        cache: &mut BackendCache,
        spec: &CandSpec,
        recent: &[u32],
    ) -> Vec<Cand> {
        dispatch!(self, cache, |n, c| n
            .forward_cands(token, pos, c, spec, recent))
    }

    fn verify_cands(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut BackendCache,
        spec: &CandSpec,
        recent: &[u32],
    ) -> Vec<Vec<Cand>> {
        dispatch!(self, cache, |n, c| n
            .verify_cands(tokens, start, c, spec, recent))
    }

    fn forward_cands_masked(
        &self,
        token: u32,
        pos: usize,
        cache: &mut BackendCache,
        spec: &CandSpec,
        recent: &[u32],
        mask: &TokenMask,
    ) -> Vec<Cand> {
        dispatch!(self, cache, |n, c| n
            .forward_cands_masked(token, pos, c, spec, recent, mask))
    }

    fn verify_cands_masked(
        &self,
        tokens: &[u32],
        start: usize,
        cache: &mut BackendCache,
        spec: &CandSpec,
        recent: &[u32],
        masks: &[Option<&TokenMask>],
    ) -> Vec<Vec<Cand>> {
        dispatch!(self, cache, |n, c| n
            .verify_cands_masked(tokens, start, c, spec, recent, masks))
    }

    fn prefill_logits(&self, tokens: &[u32], start: usize, cache: &mut BackendCache) -> Vec<f32> {
        dispatch!(self, cache, |n, c| n.prefill_logits(tokens, start, c))
    }

    fn prefill_batch(&self) -> usize {
        match &self.0 {
            Inner::Cpu(n) => n.prefill_batch(),
            Inner::Cuda(n) => n.prefill_batch(),
            Inner::Hybrid(n) => n.prefill_batch(),
            Inner::Pipeline(n) => n.prefill_batch(),
            Inner::Moe(n) => n.prefill_batch(),
        }
    }

    fn prompt_chunks(
        &self,
        n: usize,
        start: usize,
        cache: &BackendCache,
    ) -> Vec<std::ops::Range<usize>> {
        match (&self.0, &cache.0) {
            (Inner::Cpu(net), CacheInner::Cpu(c)) => net.prompt_chunks(n, start, c),
            (Inner::Cuda(net), CacheInner::Cuda(c)) => net.prompt_chunks(n, start, c),
            (Inner::Hybrid(net), CacheInner::Hybrid(c)) => net.prompt_chunks(n, start, c),
            (Inner::Pipeline(net), CacheInner::Pipeline(c)) => net.prompt_chunks(n, start, c),
            (Inner::Moe(net), CacheInner::Moe(c)) => net.prompt_chunks(n, start, c),
            _ => panic!("a cache of another backend"),
        }
    }
}

/// Continuous batching runs on the GPU model only: the CPU and a split
/// serve one request at a time (`new_pool` says so).
/// A `Backend`'s slot pool (`BatchLm::new_pool`): the whole-GPU model's,
/// or a MoE model's (qwen3moe, gpt-oss: the GPU half's pool and the
/// experts' scratch). Opaque, as `Backend`.
pub enum BackendPool {
    Cuda(Box<CudaPool<'static>>),
    Moe(Box<MoePool<'static>>),
}

/// `BatchLm::$f(net, pool, args..)` on the backend's net and its pool (each
/// arm its own types: `CudaQwen2` / `CudaPool`, `MoeQwen3` / `MoePool`, both
/// `BatchLm`); a pool is only ever its own backend's. `pool_call_mut!`: the
/// pool by `&mut`.
macro_rules! pool_call {
    ($b:expr, $pool:expr, $f:ident($($a:expr),*)) => {
        match (&$b.0, $pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => BatchLm::$f(&**n, &**p $(, $a)*),
            (Inner::Moe(n), BackendPool::Moe(p)) => BatchLm::$f(&**n, &**p $(, $a)*),
            _ => unreachable!("a pool of another backend"),
        }
    };
}

macro_rules! pool_call_mut {
    ($b:expr, $pool:expr, $f:ident($($a:expr),*)) => {
        match (&$b.0, $pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => BatchLm::$f(&**n, &mut **p $(, $a)*),
            (Inner::Moe(n), BackendPool::Moe(p)) => BatchLm::$f(&**n, &mut **p $(, $a)*),
            _ => unreachable!("a pool of another backend"),
        }
    };
}

impl BatchLm for Backend<'_> {
    type Pool = BackendPool;

    fn new_pool(&self, slots: usize, ctx: usize) -> Result<Self::Pool, String> {
        match &self.0 {
            Inner::Cuda(n) => n.pool(slots, ctx).map(|p| BackendPool::Cuda(Box::new(p))),
            Inner::Moe(n) => n
                .new_pool(slots, ctx)
                .map(|p| BackendPool::Moe(Box::new(p))),
            _ => Err("batching many requests is GPU-only (--device cuda, every layer)".into()),
        }
    }

    fn new_pool_paged(&self, slots: usize, ctx: usize, pages: usize) -> Result<Self::Pool, String> {
        match &self.0 {
            Inner::Cuda(n) => n
                .pool_with(
                    slots,
                    ctx,
                    Some(pages),
                    crate::cuda::qwen2::pages::shuffle_env(),
                )
                .map(|p| BackendPool::Cuda(Box::new(p))),
            Inner::Moe(n) => n
                .new_pool_paged(slots, ctx, pages)
                .map(|p| BackendPool::Moe(Box::new(p))),
            _ => Err("batching many requests is GPU-only (--device cuda, every layer)".into()),
        }
    }

    fn feed_slot(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        pool_call_mut!(self, pool, feed_slot(slot, tokens, start))
    }

    fn step(&self, pool: &mut Self::Pool, rows: &[SeqRow]) -> Result<Vec<RowOut>, StepError> {
        pool_call_mut!(self, pool, step(rows))
    }

    fn slot_cache(&self, pool: &Self::Pool, slot: usize) -> Result<BackendCache, String> {
        match (&self.0, pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => n
                .slot_view_bare(p, slot)
                .map(|c| BackendCache(CacheInner::Cuda(Box::new(c)))),
            (Inner::Moe(n), BackendPool::Moe(p)) => n
                .slot_cache(p, slot)
                .map(|c| BackendCache(CacheInner::Moe(Box::new(c)))),
            _ => unreachable!("a pool of another backend"),
        }
    }

    fn move_slot_cache(
        &self,
        pool: &Self::Pool,
        cache: &mut BackendCache,
        slot: usize,
    ) -> Result<(), String> {
        match (&self.0, pool, &mut cache.0) {
            (Inner::Cuda(n), BackendPool::Cuda(p), CacheInner::Cuda(c)) => {
                n.retarget_view(p, c, slot)
            }
            (Inner::Moe(n), BackendPool::Moe(p), CacheInner::Moe(c)) => {
                n.move_slot_cache(p, c, slot)
            }
            _ => Err("move_slot_cache: a cache of another backend".into()),
        }
    }

    fn adopt(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        cache: &BackendCache,
        n: usize,
    ) -> Result<(), String> {
        match (&self.0, pool, &cache.0) {
            (Inner::Cuda(m), BackendPool::Cuda(p), CacheInner::Cuda(c)) => {
                m.adopt_cache(p, slot, c, n).map(|_| ())
            }
            (Inner::Moe(m), BackendPool::Moe(p), CacheInner::Moe(c)) => {
                BatchLm::adopt(&**m, p, slot, c, n)
            }
            _ => Err("adopt: a cache of another backend".into()),
        }
    }

    fn pass_max(&self, pool: &Self::Pool) -> usize {
        pool_call!(self, pool, pass_max())
    }

    fn reserve(&self, pool: &mut Self::Pool, slot: usize, hi: usize) -> Result<usize, String> {
        pool_call_mut!(self, pool, reserve(slot, hi))
    }

    fn release(&self, pool: &mut Self::Pool, slot: usize, lo: usize) -> Result<(), String> {
        pool_call_mut!(self, pool, release(slot, lo))
    }

    fn pages(&self, pool: &Self::Pool) -> Option<PoolPages> {
        pool_call!(self, pool, pages())
    }

    fn slot_pages(&self, pool: &Self::Pool, slot: usize) -> Vec<u32> {
        pool_call!(self, pool, slot_pages(slot))
    }

    fn map_pages(&self, pool: &mut Self::Pool, slot: usize, pages: &[u32]) -> Result<(), String> {
        pool_call_mut!(self, pool, map_pages(slot, pages))
    }

    fn replace_pages(
        &self,
        pool: &mut Self::Pool,
        slot: usize,
        swaps: &[(usize, u32)],
    ) -> Result<(), String> {
        pool_call_mut!(self, pool, replace_pages(slot, swaps))
    }

    fn pin_page(&self, pool: &mut Self::Pool, page: u32) -> Result<(), String> {
        pool_call_mut!(self, pool, pin_page(page))
    }

    fn unpin_page(&self, pool: &mut Self::Pool, page: u32) -> Result<(), String> {
        pool_call_mut!(self, pool, unpin_page(page))
    }

    #[cfg(debug_assertions)]
    fn same_page_bytes(&self, pool: &Self::Pool, a: u32, b: u32) -> Result<bool, String> {
        pool_call!(self, pool, same_page_bytes(a, b))
    }

    #[cfg(any(test, debug_assertions))]
    fn page_state(&self, pool: &Self::Pool, page: u32) -> Option<(u32, bool)> {
        pool_call!(self, pool, page_state(page))
    }

    fn busy_pages(&self, pool: &Self::Pool, busy: &[bool], mine: &[u32]) -> Option<usize> {
        pool_call!(self, pool, busy_pages(busy, mine))
    }

    fn excl_pages(&self, pool: &Self::Pool, slot: usize) -> Option<usize> {
        pool_call!(self, pool, excl_pages(slot))
    }

    #[cfg(debug_assertions)]
    fn assert_writable(&self, pool: &Self::Pool, slot: usize, lo: usize, hi: usize) {
        pool_call!(self, pool, assert_writable(slot, lo, hi))
    }

    #[cfg(debug_assertions)]
    fn check_pages(&self, pool: &Self::Pool) {
        pool_call!(self, pool, check_pages())
    }

    fn lend_scratch(&self, pool: &mut Self::Pool, cache: &mut BackendCache) -> Result<(), String> {
        match (&self.0, pool, &mut cache.0) {
            (Inner::Cuda(n), BackendPool::Cuda(p), CacheInner::Cuda(c)) => n.lend_scratch(p, c),
            (Inner::Moe(n), BackendPool::Moe(p), CacheInner::Moe(c)) => {
                BatchLm::lend_scratch(&**n, p, c)
            }
            _ => Err("lend_scratch: a cache of another backend".into()),
        }
    }

    fn return_scratch(
        &self,
        pool: &mut Self::Pool,
        cache: &mut BackendCache,
    ) -> Result<(), String> {
        match (&self.0, pool, &mut cache.0) {
            (Inner::Cuda(n), BackendPool::Cuda(p), CacheInner::Cuda(c)) => n.return_scratch(p, c),
            (Inner::Moe(n), BackendPool::Moe(p), CacheInner::Moe(c)) => {
                BatchLm::return_scratch(&**n, p, c)
            }
            _ => Err("return_scratch: a cache of another backend".into()),
        }
    }

    // The RAM tier's page image: byte copies of the GPU half's pool rows
    // (`pool_page_io`: nothing numeric runs), a MoE pool's as a dense one's.

    fn page_bytes(&self, pool: &Self::Pool) -> Option<usize> {
        match (&self.0, pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => n.pool_page_bytes(p),
            (Inner::Moe(n), BackendPool::Moe(p)) => n.gpu_net().pool_page_bytes(&p.p),
            _ => None,
        }
    }

    fn host_alloc(&self, bytes: usize) -> Result<crate::cuda::HostBuf<'static>, String> {
        match &self.0 {
            // SAFETY: page memory: the tier copies into a slot before it
            // copies out of it (the trait's contract).
            Inner::Cuda(n) => unsafe { n.gpu().host_alloc_uninit(bytes) },
            // SAFETY: as above.
            Inner::Moe(n) => unsafe { n.gpu_net().gpu().host_alloc_uninit(bytes) },
            _ => Err("no host pages on this backend".into()),
        }
    }

    fn host_allocator(&self) -> Option<crate::cuda::HostAllocator> {
        match &self.0 {
            Inner::Cuda(n) => Some(n.gpu().host_allocator()),
            Inner::Moe(n) => Some(n.gpu_net().gpu().host_allocator()),
            _ => None,
        }
    }

    unsafe fn host_adopt(&self, addr: usize, bytes: usize) -> crate::cuda::HostBuf<'static> {
        match &self.0 {
            // SAFETY: the caller's (the trait's contract).
            Inner::Cuda(n) => unsafe { n.gpu().adopt_host(addr, bytes) },
            // SAFETY: as above.
            Inner::Moe(n) => unsafe { n.gpu_net().gpu().adopt_host(addr, bytes) },
            _ => unreachable!("no host pages on this backend"),
        }
    }

    fn page_out(
        &self,
        pool: &Self::Pool,
        slot: usize,
        page: usize,
        host: &mut crate::cuda::HostBuf<'static>,
        at: usize,
    ) -> Result<(), String> {
        match (&self.0, pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => {
                n.pool_page_io(p, slot, page, host, at, false)
            }
            (Inner::Moe(n), BackendPool::Moe(p)) => {
                (n.gpu_net()).pool_page_io(&p.p, slot, page, host, at, false)
            }
            _ => unreachable!("a pool of another backend"),
        }
    }

    fn page_out_id(
        &self,
        pool: &Self::Pool,
        page: u32,
        host: &mut crate::cuda::HostBuf<'static>,
        at: usize,
    ) -> Result<(), String> {
        match (&self.0, pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => n.pool_page_id_io(p, page, host, at, false),
            (Inner::Moe(n), BackendPool::Moe(p)) => {
                (n.gpu_net()).pool_page_id_io(&p.p, page, host, at, false)
            }
            _ => unreachable!("a pool of another backend"),
        }
    }

    fn page_in(
        &self,
        pool: &Self::Pool,
        slot: usize,
        page: usize,
        host: &mut crate::cuda::HostBuf<'static>,
        at: usize,
    ) -> Result<(), String> {
        match (&self.0, pool) {
            (Inner::Cuda(n), BackendPool::Cuda(p)) => n.pool_page_io(p, slot, page, host, at, true),
            (Inner::Moe(n), BackendPool::Moe(p)) => {
                (n.gpu_net()).pool_page_io(&p.p, slot, page, host, at, true)
            }
            _ => unreachable!("a pool of another backend"),
        }
    }
}

#[cfg(test)]
mod paged_place_tests {
    use super::*;
    use crate::hybrid::{Placement, choose_placement};

    const GIB: u64 = 1 << 30;

    /// A model of `w` GiB of weights, `kib` KiB of KV per position and
    /// `scratch` GiB of scratch (+ HEADROOM-like 0.25 GiB).
    fn curve(w: f64, kib: u64, scratch: f64) -> impl Fn(usize) -> u64 {
        move |c| ((w + scratch + 0.25) * GIB as f64) as u64 + c as u64 * kib * 1024
    }

    /// Paged placement then main's rule: (on the GPU, its planned ctx) or a
    /// split; `split_layers` what the split would put on the GPU.
    fn place(free: u64, ctx: usize, fit: bool, w: &dyn Fn(usize) -> u64) -> Placement {
        match paged_placement(free, ctx, fit, w) {
            PagedPlace::WholeShrunk => Placement::Gpu { ctx: 0 },
            PagedPlace::Main { free } => choose_placement(free, ctx, fit, w, || Ok(35)).unwrap(),
        }
    }

    /// Qwen2.5-14B Q4_K_M, `--kv q8 --ctx 32768` on a 12 GB card with
    /// 11.2 GiB free (the bella case): one full 32k sequence doesn't fit
    /// beside the weights, so it splits as main does (no 400 for a prompt
    /// main accepts); `--ctx 16384` fits whole.
    #[test]
    fn paged_placement_14b() {
        let w = curve(8.37, 99, 0.6);
        let free = (11.2 * GIB as f64) as u64;
        assert!(matches!(
            place(free, 32768, false, &w),
            Placement::Split { .. }
        ));
        assert_eq!(place(free, 16384, false, &w), Placement::Gpu { ctx: 16384 });
    }

    /// Squeezed VRAM (another process holds 0.7 GiB more): --ctx 16384 isn't
    /// shortened to what fits all-GPU, it splits; without --ctx the model
    /// stays on the GPU with a shorter context (the pages cap it).
    #[test]
    fn paged_placement_squeezed_splits_rather_than_shrinks() {
        let w = curve(8.37, 99, 0.6);
        let free = (10.5 * GIB as f64) as u64;
        assert!(matches!(
            place(free, 16384, false, &w),
            Placement::Split { .. }
        ));
        assert_eq!(
            paged_placement(free, 32768, true, &w),
            PagedPlace::WholeShrunk
        );
        // Past even the floor: main's rule (it shrinks or splits).
        let tiny = (9.5 * GIB as f64) as u64;
        assert!(matches!(
            paged_placement(tiny, 32768, true, &w),
            PagedPlace::Main { .. }
        ));
    }

    /// Wherever main places every layer on the GPU with one --ctx cache, the
    /// paged placement does too (and splits where main splits): 14B q8 at
    /// --ctx 16384 and 32768 over a sweep of free VRAM.
    #[test]
    fn paged_placement_matches_main_with_ctx() {
        let w = curve(8.37, 99, 0.6);
        for ctx in [8192, 16384, 32768] {
            for tenth in 90..=130 {
                let free = (tenth as f64 / 10.0 * GIB as f64) as u64;
                let main = choose_placement(free, ctx, false, &w, || Ok(35)).unwrap();
                assert_eq!(place(free, ctx, false, &w), main, "ctx {ctx} free {tenth}");
            }
        }
    }

    /// Qwen2.5-7B Q4_K_M f16 at 32768 on the same card: the whole model
    /// with the full context, with --ctx or without.
    #[test]
    fn paged_placement_all_gpu_kept() {
        let w = curve(4.36, 56, 0.8);
        let free = (11.2 * GIB as f64) as u64;
        assert_eq!(place(free, 32768, false, &w), Placement::Gpu { ctx: 32768 });
        assert_eq!(place(free, 32768, true, &w), Placement::Gpu { ctx: 32768 });
    }
}
