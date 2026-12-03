//! `axon serve`'s continuous batching on the GPU (stage S2-lite of
//! specs/r4-serve.md, brief specs/r6-pick.md §4): a pool of slots and the
//! multi-sequence step.
//!
//! The pool is one cache whose rows are pages of 64 positions (specs
//! r11 §2, pages.rs): slot s's position t is at row
//! `tab[s * cap + t / 64] * 64 + t % 64`, `tab` the pool's page table on
//! the device (fixed address: graphs hold it; contents change) and
//! `PageMap` its host side. A slot holds pages only for the positions it
//! has (`ensure` before a feed or step writes past them, `release` when
//! its rows are dropped), so `ctx` is a slot's cap, not a reservation.
//! With AXON_PAGED_KV=0 the pool is plain: slot s holds rows s * ctx..
//! (the layout before paging). A prompt is fed into its slot by the
//! batched passes as `feed_batch` (`Place::Seq` with the slot's first
//! table entry, or row); a step runs one token of each
//! of many sequences together (`Place::Rows`: per token its position and
//! cache row, prefill.cu "Placement"), its attention the decode kernel per
//! query on its own slot's rows. Every kernel does per token what the
//! one-sequence pass does on the same position and rows, so each row's
//! cache rows, logits, picks and candidates are the bits `Lm` gives that
//! sequence alone (`forward_argmax`, `forward_cands`), whatever else is in
//! the step: the server's output doesn't depend on its load.
//!
//! The step's head: the greedy rows take `argmax_b` (verify_argmax's
//! pick), the sampled ones sample.cu with a penalty per row (S's
//! SP_PER_ROW layout) and the step's largest k (a row wanting fewer keeps
//! the first ones: the k best are a prefix of any larger k's); past
//! CAND_MAX (top_k off) a row's logits come back and the host selects, as
//! `forward_cands` does.
//!
//! A step's kernels depend only on its row counts (rows, greedy, sampled
//! on the device): each such shape is captured into a CUDA graph on first
//! use (its inputs copied in before it runs), as the decode step's is, so
//! a step costs one launch (AXON_CUDA_GRAPHS=0: kernel by kernel).

use super::batch::{BatchIn, HEAD_SUB, MoeHook, Place, RowAt, passes};
use super::pages::{self, NoPages, PAGE, PageMap};
use super::*;
use crate::lm::{BatchLm, PoolPages, RowHead, RowOut, SeqRow, StepError};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::Ordering::Relaxed;

/// sample.cu SP_PER_ROW: S[1] when each row has its own penalty.
const SP_PER_ROW: u32 = u32::MAX;

/// A pool of `slots` sequences of up to `ctx` positions each.
pub struct CudaPool<'g> {
    c: CudaCache<'g>,
    slots: usize,
    ctx: usize,
    /// Paged: which pages each slot holds (`c.tab` its device mirror; the
    /// last page, `sink`, is in no slot: table entries of positions a slot
    /// doesn't hold point there). None: plain rows (AXON_PAGED_KV=0).
    pm: Option<PageMap>,
    /// Most rows per step (logits scratch rows).
    rows_max: usize,
    /// Tokens per batched pass (the batch scratch's, kept here: the
    /// scratch may be lent to a view, `lend_scratch`).
    pass_max: usize,
    /// Captured steps by (rows, greedy rows, + device-sampled rows): a
    /// step's kernels and their arguments depend on nothing else (its
    /// tokens, places and S are copied in before the graph runs).
    /// Each with the step count of its last use: the least recently used
    /// one goes when one more is needed past MAX_GRAPHS.
    graphs: HashMap<(usize, usize, usize), (Graph<'g>, u64)>,
    steps: u64,
}

/// Captured steps kept at most.
const MAX_GRAPHS: usize = 64;

/// VRAM a captured step graph takes, about (MEASURED, bella sm_120,
/// 1019-045116-c9d3 `pool_graph_bytes`: 8 step graphs of 1-16 rows took
/// 4 MiB of the driver's 2 MiB-granular memory, a view's decode graph and a
/// first kernel-by-kernel launch 0): the plan reserves it for the pool's
/// MAX_GRAPHS and the view's 6, so graphs are made in memory set aside
/// rather than out of POOL_SPARE (a capture that still runs out falls back
/// to kernels: `step_checked`).
const GRAPH_BYTES: usize = 512 << 10;

/// The graphs' share of a paged serve's VRAM (`serve_paged_bytes`): the
/// pool's MAX_GRAPHS captured steps and its view's 6. A MoE placement
/// sets it aside before its resident experts (`moe::place_resident`).
pub(crate) const SERVE_GRAPH_BYTES: usize = (MAX_GRAPHS + 6) * GRAPH_BYTES;

/// A slot's positions at most: kernels take a pass's start as an i32.
const POS_MAX: usize = i32::MAX as usize;

/// A pool shape's KV rows per array (`pages`: the pages and the sink
/// page after them; None: every slot's ctx rows) and page-table entries
/// (plain: none), or why no pool has that shape. Checked arithmetic only:
/// `pool_with` asks before it allocates anything, the byte estimates
/// before they multiply. Rows and table entries reach the device as u32
/// (`RowAt`), positions as i32 (`POS_MAX`).
fn pool_shape(slots: usize, ctx: usize, pages: Option<usize>) -> Result<(usize, usize), String> {
    let rows = match pages {
        None => slots.checked_mul(ctx),
        Some(n) => n.checked_add(1).and_then(|n| n.checked_mul(PAGE)),
    };
    let rows = rows
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or_else(|| format!("{slots} slots of {ctx} positions: too many"))?;
    if ctx > POS_MAX {
        return Err(format!("slots of {ctx} positions: more than {POS_MAX}"));
    }
    let entries = match pages {
        None => 0,
        Some(_) => slots
            .checked_mul(ctx.div_ceil(PAGE))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(|| {
                format!("{slots} slots of {ctx} positions: a page table past u32 entries")
            })?,
    };
    Ok((rows, entries))
}

/// Rows a bare view's sampling buffers are made for (`view_samp`): a
/// verify pass of drafting K + 1 rows, K up to 63. More (--draft 64+ with
/// sampling) grows them at the request (an allocation then).
const VIEW_SAMP_ROWS: usize = 64;

impl<'g> CudaQwen2<'g> {
    /// VRAM a pool of `slots` x `ctx` (`pool_bytes_kv`) and the
    /// single-request cache, a view of a slot (`slot_view`: its scratch,
    /// no KV of its own), take with caches of type `kv` (the model's, or
    /// serve's `--kv q8` hint).
    /// A shape no pool has (`pool_shape`) takes usize::MAX: more than
    /// any GPU's, never a wrapped estimate (here and in the other pool
    /// estimates).
    pub(crate) fn serve_bytes_kv(&self, kv: CacheKv, slots: usize, ctx: usize) -> usize {
        if ctx > POS_MAX {
            return usize::MAX;
        }
        (self.cache_bytes_kv(kv, ctx) - self.kv_cache_bytes(kv, ctx))
            .saturating_add(self.pool_bytes_kv(kv, slots, ctx))
    }

    /// A cache of slot `slot`'s rows of `p` (`Lm`'s calls on it read and
    /// write that slot's KV bytes, its own scratch and graphs beside), or
    /// why there's no room for its scratch. The single-request path of
    /// `axon serve` runs in a slot this way (`retarget_view` picks which,
    /// per request): no cache beside the pool, and
    /// its rows are the slot's for the batch to take over (`adopt_cache`
    /// copies nothing).
    #[cfg_attr(not(test), allow(dead_code))] // serve takes `slot_view_bare`
    pub(crate) fn slot_view(&self, p: &CudaPool<'g>, slot: usize) -> Result<CudaCache<'g>, String> {
        self.slot_view_with(p, slot, true)
    }

    /// `slot_view` of a paged pool without batch scratch of its own (serve's
    /// single-request cache: `BatchLm::slot_cache`): its batched passes
    /// (prefill, verify) run on the pool's, lent while it runs
    /// (`lend_scratch` .. `return_scratch`), as the pool and the view never
    /// run at once. A plain pool's view has its own (as before paging).
    pub(crate) fn slot_view_bare(
        &self,
        p: &CudaPool<'g>,
        slot: usize,
    ) -> Result<CudaCache<'g>, String> {
        let mut c = self.slot_view_with(p, slot, p.pm.is_none())?;
        if p.pm.is_some() {
            // Its sampling buffers at their largest now (they'd grow on a
            // sampled request otherwise: an allocation then, with the pages
            // holding all but the plan's spare, could fail the engine).
            let (need, rows) = self.view_samp(p.ctx);
            self.samp_bufs(&mut c, need, rows)?;
        }
        Ok(c)
    }

    /// The bare view's sampling buffers (S u32s, rows): a verify pass of up
    /// to VIEW_SAMP_ROWS rows (drafting K + 1) with a penalty window of the
    /// whole context per row.
    fn view_samp(&self, ctx: usize) -> (usize, usize) {
        let rows = VIEW_SAMP_ROWS;
        (8 + rows * (1 + ctx.min(self.vocab)), rows)
    }

    /// The pool's batch scratch, lent to `c` (its bare view: `slot_view_bare`;
    /// a view with scratch of its own: nothing to do). The pool's own passes
    /// can't run until `return_scratch`. The buffers move, their addresses
    /// don't: the pool's captured steps hold them still.
    pub(crate) fn lend_scratch(
        &self,
        p: &mut CudaPool<'g>,
        c: &mut CudaCache<'g>,
    ) -> Result<(), String> {
        if c.b.is_some() {
            return Ok(());
        }
        if !Rc::ptr_eq(&c.kv, &p.c.kv) {
            return Err("lend_scratch: not a view of this pool".into());
        }
        let mut b =
            p.c.b
                .take()
                .ok_or("lend_scratch: the pool's scratch is lent")?;
        // A one-sequence cache's head writes one row per launch.
        b.logits_rows = false;
        c.b = Some(b);
        Ok(())
    }

    /// `lend_scratch` undone (a no-op for a view with scratch of its own).
    pub(crate) fn return_scratch(
        &self,
        p: &mut CudaPool<'g>,
        c: &mut CudaCache<'g>,
    ) -> Result<(), String> {
        if p.c.b.is_some() {
            return Ok(());
        }
        if !Rc::ptr_eq(&c.kv, &p.c.kv) {
            return Err("return_scratch: not a view of this pool".into());
        }
        let mut b =
            c.b.take()
                .ok_or("return_scratch: the view holds no scratch")?;
        b.logits_rows = true;
        p.c.b = Some(b);
        Ok(())
    }

    fn slot_view_with(
        &self,
        p: &CudaPool<'g>,
        slot: usize,
        batch: bool,
    ) -> Result<CudaCache<'g>, String> {
        if slot >= p.slots {
            return Err(format!("slot {slot} of a {}-slot pool", p.slots));
        }
        if p.pm.is_none() {
            let shared = (p.c.kv.clone(), p.c.rows, slot * p.ctx);
            return self.make_cache(p.ctx, p.c.mode, p.ctx, Some(shared), true);
        }
        // Paged: the pool's arrays from row 0 and its table from the slot's
        // first entry. Its positions go to the cap whatever the pool's rows
        // (the caller `reserve`s pages for those the `Lm` calls write: past
        // them, the table points at the sink page).
        let shared = (p.c.kv.clone(), p.c.rows, 0);
        let mut c = self.make_cache(p.ctx.min(p.c.rows), p.c.mode, p.ctx, Some(shared), batch)?;
        c.max_ctx = p.ctx;
        c.tab = p.c.tab.clone();
        c.tab0 = p.base(slot);
        Ok(c)
    }

    /// VRAM a pool of `slots` x `ctx` takes with caches of type `kv`
    /// (`pool` checks it is free).
    fn pool_bytes_kv(&self, kv: CacheKv, slots: usize, ctx: usize) -> usize {
        if pages::paged_env() {
            let pages = slots.saturating_mul(ctx.div_ceil(PAGE));
            return self.pool_paged_bytes(kv, slots, ctx, pages);
        }
        if pool_shape(slots, ctx, None).is_err() {
            return usize::MAX;
        }
        (self.cache_bytes_kv(kv, ctx) - self.kv_cache_bytes(kv, ctx)
            + self.kv_cache_bytes(kv, slots * ctx)
            + self.batch_for(ctx) * 8)
            .saturating_add(
                slots
                    .saturating_sub(HEAD_SUB)
                    .saturating_mul(self.vocab * 4),
            )
    }

    /// `serve_bytes_kv` of a paged pool (`pool_paged_bytes`).
    /// (The view is bare: `slot_view_bare`, the pool's batch scratch lent.)
    pub(crate) fn serve_paged_bytes(
        &self,
        kv: CacheKv,
        slots: usize,
        ctx: usize,
        pages: usize,
    ) -> usize {
        if ctx > POS_MAX {
            return usize::MAX;
        }
        let (need, rows) = self.view_samp(ctx);
        // The view's sampling buffers (S, host-pinned aside: out, part).
        let samp = need * 4
            + rows * CAND_MAX * 8
            + batch::HEAD_SUB * self.vocab.div_ceil(TK_SLICE) * CAND_MAX * 8;
        (self.cache_bytes_kv(kv, ctx)
            - self.kv_cache_bytes(kv, ctx)
            - self.batch_bytes(self.batch_for(ctx), ctx)
            + samp
            + SERVE_GRAPH_BYTES)
            .saturating_add(self.pool_paged_bytes(kv, slots, ctx, pages))
    }

    /// Bytes of one page (PAGE positions of every layer) of a `kv` cache.
    pub(crate) fn page_bytes(&self, kv: CacheKv) -> usize {
        self.kv_cache_bytes(kv, PAGE)
    }

    /// VRAM a paged pool of `pages` pages for `slots` slots of up to `ctx`
    /// positions takes (`pool_paged`; its scratch is sized by `ctx`).
    pub(crate) fn pool_paged_bytes(
        &self,
        kv: CacheKv,
        slots: usize,
        ctx: usize,
        pages: usize,
    ) -> usize {
        if pool_shape(slots, ctx, Some(pages)).is_err() {
            return usize::MAX;
        }
        (self.cache_bytes_kv(kv, ctx) - self.kv_cache_bytes(kv, ctx)
            + self.kv_cache_bytes(kv, (pages + 1) * PAGE)
            + slots * ctx.div_ceil(PAGE) * 4
            + self.batch_for(ctx) * 8)
            .saturating_add(
                slots
                    .saturating_sub(HEAD_SUB)
                    .saturating_mul(self.vocab * 4),
            )
    }

    /// A pool of `slots` sequences of up to `ctx` positions, in the model's
    /// KV type, or why there's no room for it: paged with a page for every
    /// position of every slot (AXON_PAGE_SHUFFLE: in a shuffled order), or
    /// plain with AXON_PAGED_KV=0.
    pub(crate) fn pool(&self, slots: usize, ctx: usize) -> Result<CudaPool<'g>, String> {
        let pages = pages::paged_env().then(|| slots.saturating_mul(ctx.div_ceil(PAGE)));
        self.pool_with(slots, ctx, pages, pages::shuffle_env())
    }

    /// A paged pool of `pages` pages for `slots` slots of up to `ctx`
    /// positions each (`pages` None: plain, every slot its ctx rows);
    /// `shuffle`: pages handed out in a seeded random order.
    pub(crate) fn pool_with(
        &self,
        slots: usize,
        ctx: usize,
        pages: Option<usize>,
        shuffle: Option<u64>,
    ) -> Result<CudaPool<'g>, String> {
        if slots == 0 || ctx == 0 || pages == Some(0) {
            return Err("a pool needs at least one slot, position and page".into());
        }
        // Every bound before any allocation: a shape no pool can have is an
        // Err, not a wrapped size, an overflowing Vec or an allocation the
        // host can't make.
        let (max_ctx, entries) = pool_shape(slots, ctx, pages)?;
        if self.first > 0 {
            return Err("no pool on a split model's GPU half".into());
        }
        // The batch scratch `try_cache_at` makes takes `batch_for(ctx)`
        // tokens a pass; a step's rows are a pass's.
        let rows_max = slots.max(HEAD_SUB);
        let pass = self.batch_for(ctx);
        if rows_max > pass {
            return Err(format!("{slots} slots: more than a pass's {pass} tokens"));
        }
        let g = self.gpu;
        // The page table (4 bytes an entry, on the device; staged on the
        // host): checked against the free VRAM before either is made.
        if entries > 0 {
            let free = g.info()?.free_bytes;
            if (entries * 4) as u64 > free {
                return Err(format!(
                    "{slots} slots of {ctx} positions: a {:.2} GiB page table, {:.2} GiB is free",
                    (entries * 4) as f64 / GIB,
                    free as f64 / GIB
                ));
            }
        }
        let mut c = self.try_cache_at(max_ctx, self.kv, ctx)?;
        let pm = match pages {
            None => None,
            Some(n) => {
                // Every entry at the sink until a slot takes pages.
                let mut t = Vec::new();
                t.try_reserve_exact(entries)
                    .map_err(|e| format!("a page table of {entries} entries: {e}"))?;
                t.resize(entries, n as u32);
                let tab = g.upload(&t)?;
                c.tab = Some(Rc::new(tab));
                Some(PageMap::new(slots, ctx.div_ceil(PAGE), n, shuffle))
            }
        };
        let b = c.b.as_mut().expect("batch scratch");
        if rows_max > b.max {
            return Err(format!(
                "{slots} slots: more than a pass's {} tokens",
                b.max
            ));
        }
        b.rp = Some((g.alloc(b.max * 8)?, g.host_alloc(b.max * 8)?));
        if rows_max > HEAD_SUB {
            b.logits = g.alloc(rows_max * self.vocab * 4)?;
        }
        b.logits_rows = true;
        // S for every row with as many penalty ids as a row can have (the
        // distinct tokens of a window of at most ctx), made up front: it is
        // never reallocated (the graphs hold its address).
        self.samp_bufs(&mut c, 8 + rows_max * (2 + ctx.min(self.vocab)), rows_max)?;
        let pass_max = c.b.as_ref().map_or(1, |b| b.max);
        Ok(CudaPool {
            c,
            slots,
            ctx,
            pm,
            rows_max,
            pass_max,
            graphs: HashMap::new(),
            steps: 0,
        })
    }

    /// `BatchLm::feed_slot`: the passes of `feed_batch`, into the slot.
    pub(crate) fn feed_slot(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        self.feed_slot_hooked(p, slot, tokens, start, None)
    }

    /// `feed_slot`, a mixture-of-experts layer's FFN by `moe`
    /// (`pass_hooked`'s hook: `moe_pool_feed`, with the MoE pool's scratch
    /// for passes of up to `pass_max` tokens).
    pub(super) fn feed_slot_hooked(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        tokens: &[u32],
        start: usize,
        mut moe: Option<&mut MoeHook>,
    ) -> Result<(), String> {
        // Checked: a caller's start near usize::MAX is an Err, not a
        // wrapped end that passes (p.ctx <= POS_MAX: every position fits
        // the kernels' i32).
        let end = start.checked_add(tokens.len());
        let Some(end) = end.filter(|&e| slot < p.slots && e <= p.ctx) else {
            return Err(format!(
                "feed_slot: slot {slot} positions {start}.. ({} tokens; pool {} x {})",
                tokens.len(),
                p.slots,
                p.ctx
            ));
        };
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("token {t} out of range"));
        }
        if p.c.b.is_none() {
            return Err("feed_slot: the pool's scratch is lent (`return_scratch` first)".into());
        }
        let short = self.reserve(p, slot, end)?;
        if short > 0 {
            return Err(format!(
                "feed_slot: slot {slot} positions {start}..{end}: {short} KV pages short"
            ));
        }
        #[cfg(debug_assertions)]
        {
            p.debug_tab();
            if let Some(m) = &p.pm {
                m.assert_writable(slot, start, end);
            }
        }
        let max = p.pass_max();
        let base = p.base(slot);
        for r in passes(tokens.len(), max) {
            let input = BatchIn::Tokens(&tokens[r.clone()]);
            let place = Place::Seq {
                start: start + r.start,
                base,
            };
            let on = &mut |_: &'static str| Ok(());
            let moe = moe.as_deref_mut();
            self.pass_hooked(&mut p.c, input, place, Head::No, None, 0, on, moe)?;
        }
        self.gpu.sync()
    }

    /// `BatchLm::step`.
    pub(crate) fn step_rows(
        &self,
        p: &mut CudaPool<'g>,
        rows: &[SeqRow],
    ) -> Result<Vec<RowOut>, StepError> {
        self.step_rows_hooked(p, rows, None, true)
    }

    /// `step_rows`, a mixture-of-experts layer's FFN by `moe` (`moe_pool_step`).
    /// `capture`: the step may run as a captured graph (`step_checked`): the
    /// hook only enqueues (every MoE layer resident, no profile); a host
    /// round trip waits on the stream, so a step with one runs kernel by
    /// kernel (the same kernels in the same order either way: the same bits).
    pub(super) fn step_rows_hooked(
        &self,
        p: &mut CudaPool<'g>,
        rows: &[SeqRow],
        moe: Option<&mut MoeHook>,
        capture: bool,
    ) -> Result<Vec<RowOut>, StepError> {
        let nb = rows.len();
        if nb == 0 {
            return Ok(Vec::new());
        }
        let bad = |e: String| Err(StepError::Input(e));
        if nb > p.rows_max {
            return bad(format!("{nb} rows: the pool takes {}", p.rows_max));
        }
        if p.c.b.is_none() {
            return bad("the pool's scratch is lent (`return_scratch` first)".into());
        }
        for r in rows {
            if r.slot >= p.slots || r.pos >= p.ctx || r.token as usize >= self.vocab {
                return bad(format!(
                    "row: token {} at {} of slot {} (pool {} x {})",
                    r.token, r.pos, r.slot, p.slots, p.ctx
                ));
            }
            if let RowHead::Sample { spec, recent, .. } = r.head {
                if recent.last() != Some(&r.token) {
                    return bad("a sampled row's recent must end with its token".into());
                }
                if spec.k == 0 {
                    return bad("a sampled row wants at least one candidate".into());
                }
            }
        }
        // Each row's page (a new one every PAGE positions). A row short of
        // pages refuses the whole step (StepError::Input, nothing run; rows
        // before it may have taken their page, which they need anyway), and
        // serve fails every request in a refused step (`Batch::step`'s
        // fail_all), so serve's `Batch::grow` takes every row's page first:
        // there this never fires. A page taken is one synchronous 4-byte
        // table write (a stream sync), once per PAGE positions per slot.
        for r in rows {
            match self.reserve(p, r.slot, r.pos + 1) {
                Ok(0) => {}
                Ok(short) => {
                    return bad(format!(
                        "row at {} of slot {}: {short} KV pages short",
                        r.pos, r.slot
                    ));
                }
                Err(e) => return Err(StepError::Device(e)),
            }
        }
        #[cfg(debug_assertions)]
        {
            p.debug_tab();
            if let Some(m) = &p.pm {
                for r in rows {
                    m.assert_writable(r.slot, r.pos, r.pos + 1);
                }
            }
        }
        self.step_checked(p, rows, moe, capture)
            .map_err(StepError::Device)
    }

    /// Pages for slot `slot`'s positions 0..hi: Ok(0) once it holds them
    /// (its new table entries copied to the device, ordered before any
    /// later work), or the pages short (nothing taken). A plain pool holds
    /// every slot's ctx rows: Ok(0).
    ///
    /// A failed page-table write (#289). `reserve`, `release` and
    /// `map_pages` write the device table before the host page map
    /// changes. Their Err leaves the host map as it was; the device table
    /// is as it was if the copy was refused, but already holds the op's
    /// new entries if the copy was enqueued and only the sync after it
    /// failed (in practice a sticky context error). A `reserve`'s or
    /// `map_pages`' new entries are past the slot's held pages, where no
    /// kernel reads or writes. A `release`'s are the sink, under positions
    /// the slot still holds: its next step would read the sink for them and
    /// write its new KV there (memory-safe, wrong bits). So:
    /// - retry the same op to make the two agree (`PageMap::plan` names the
    ///   same pages if nothing else ran; any later `reserve` or `map_pages`
    ///   that succeeds rewrites the entries past the held pages);
    /// - don't step a slot after a failed `release` until a `release` of it
    ///   succeeds.
    pub(crate) fn reserve(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        hi: usize,
    ) -> Result<usize, String> {
        if slot >= p.slots || hi > p.ctx {
            return Err(format!(
                "reserve: slot {slot} positions ..{hi} (pool {} x {})",
                p.slots, p.ctx
            ));
        }
        let Some(m) = p.pm.as_mut() else {
            return Ok(0);
        };
        if m.retired() {
            // Released pages are free once nothing in flight reads them.
            self.gpu.sync()?;
            m.flush();
        }
        // The new entries are written first, then their pages taken: a
        // failed write (an Err) leaves the host map as it was. The device
        // table may hold the new entries already (see above: retry).
        let new = match m.plan(slot, hi) {
            Ok(new) => new,
            Err(NoPages { short }) => return Ok(short),
        };
        if !new.is_empty() {
            let tab = p.c.tab.as_ref().expect("a paged pool's table");
            let e = slot * m.cap() + m.pages(slot).len();
            tab.write_at(e * 4, &new)?;
            let r = m.ensure(slot, hi).expect("the planned pages");
            debug_assert_eq!(&m.pages(slot)[r], &new[..], "the planned pages");
        }
        Ok(0)
    }

    /// Slot `slot` keeps the pages of positions 0..lo (a paged pool; plain:
    /// nothing changes): the others leave it, their table entries point at
    /// the sink, and each is free once no work in flight can read it and no
    /// other slot holds it or the prefix index pins it.
    pub(crate) fn release(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        lo: usize,
    ) -> Result<(), String> {
        if slot >= p.slots {
            return Err(format!("release: slot {slot} of {}", p.slots));
        }
        let Some(m) = p.pm.as_mut() else {
            return Ok(());
        };
        let (keep, had) = (PageMap::need(lo), m.pages(slot).len());
        if keep >= had {
            return Ok(());
        }
        let tab = p.c.tab.as_ref().expect("a paged pool's table");
        let sink = vec![m.total() as u32; had - keep];
        // Synchronous: the step in flight is done too, so the pages are free.
        // Written before the map changes (#289): after a failed write the
        // host map still gives the slot its pages, but the device table may
        // already name the sink for them (`reserve`'s doc). Don't step the
        // slot until a release of it succeeds.
        tab.write_at((slot * m.cap() + keep) * 4, &sink)?;
        m.release(slot, lo);
        m.flush();
        Ok(())
    }

    /// Shared prefixes (docs/design/shared-prefix-pages.md): append `pages`
    /// (live: another slot's, or warm in the prefix index) to slot `slot`'s
    /// pages, its positions from its held pages' end on; read only to it
    /// (`PageMap::writable`). Their table entries are written now (one
    /// synchronous copy, as `reserve`'s).
    pub(crate) fn map_pages(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        pages: &[u32],
    ) -> Result<(), String> {
        let Some(m) = p.pm.as_mut() else {
            return Err("map_pages: a plain pool has no pages to share".into());
        };
        if slot >= p.slots {
            return Err(format!("map_pages: slot {slot} of {}", p.slots));
        }
        let held = m.pages(slot).len();
        if held + pages.len() > m.cap() {
            return Err(format!(
                "map_pages: slot {slot} holds {held} pages, {} more is past its cap {}",
                pages.len(),
                m.cap()
            ));
        }
        for (i, &pg) in pages.iter().enumerate() {
            if pg as usize >= m.total() || (m.refs(pg) == 0 && !m.pinned(pg)) {
                return Err(format!("map_pages: page {pg} isn't live"));
            }
            if m.pages(slot).contains(&pg) || pages[..i].contains(&pg) {
                return Err(format!("map_pages: slot {slot} would hold page {pg} twice"));
            }
        }
        if pages.is_empty() {
            return Ok(());
        }
        // The entries first, then the map (#289): a failed write maps
        // nothing in the host map; the device table may hold the entries
        // already, past the held pages, where nothing reads (`reserve`'s
        // doc). They are `pages`, at the slot's held pages' end.
        let tab = p.c.tab.as_ref().expect("a paged pool's table");
        tab.write_at((slot * m.cap() + held) * 4, pages)?;
        let r = m.map(slot, pages);
        debug_assert_eq!(r.start, held);
        Ok(())
    }

    /// Shared prefixes: for each `(i, pg)` of `swaps`, slot `slot`'s `i`th
    /// page becomes `pg` (live: another slot's or warm; one the slot
    /// doesn't hold), read only to it, and the page it had leaves it: free
    /// once nothing in flight reads it and nothing else holds it or the
    /// prefix index pins it. The caller vouches that `pg` holds the bytes
    /// the slot's page does (the same block after the same prefix:
    /// `Batch::index_pages`, #213). Err (nothing changed) for a swap that
    /// isn't one. The table entries are written now (one synchronous copy,
    /// as `release`'s).
    pub(crate) fn replace_pages(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        swaps: &[(usize, u32)],
    ) -> Result<(), String> {
        let Some(m) = p.pm.as_mut() else {
            return Err("replace_pages: a plain pool has no pages to share".into());
        };
        if slot >= p.slots {
            return Err(format!("replace_pages: slot {slot} of {}", p.slots));
        }
        let mut after = m.pages(slot).to_vec();
        for &(i, pg) in swaps {
            if i >= after.len() {
                return Err(format!(
                    "replace_pages: slot {slot} holds {} pages, not a page {i}",
                    after.len()
                ));
            }
            if pg as usize >= m.total() || (m.refs(pg) == 0 && !m.pinned(pg)) {
                return Err(format!("replace_pages: page {pg} isn't live"));
            }
            if after.contains(&pg) {
                return Err(format!(
                    "replace_pages: slot {slot} would hold page {pg} twice"
                ));
            }
            after[i] = pg;
        }
        let (Some(lo), Some(hi)) = (
            swaps.iter().map(|s| s.0).min(),
            swaps.iter().map(|s| s.0).max(),
        ) else {
            return Ok(());
        };
        let tab = p.c.tab.as_ref().expect("a paged pool's table");
        // Synchronous: the work in flight is done too, so the pages the
        // slot gives up are free if nothing else holds them.
        tab.write_at((slot * m.cap() + lo) * 4, &after[lo..=hi])?;
        for &(i, pg) in swaps {
            m.replace(slot, i, pg);
        }
        m.flush();
        Ok(())
    }

    /// The prefix index holds page `pg` (one a slot holds): kept with its
    /// bytes after the last slot releases it, and immutable meanwhile.
    pub(crate) fn pin_page(&self, p: &mut CudaPool<'g>, pg: u32) -> Result<(), String> {
        let Some(m) = p.pm.as_mut() else {
            return Err("pin_page: a plain pool".into());
        };
        if pg as usize >= m.total() || m.refs(pg) == 0 || m.pinned(pg) {
            return Err(format!("pin_page: page {pg} isn't a held, unpinned page"));
        }
        m.pin(pg);
        Ok(())
    }

    /// The index lets page `pg` go: free once no slot holds it (after the
    /// work in flight, as `release`).
    pub(crate) fn unpin_page(&self, p: &mut CudaPool<'g>, pg: u32) -> Result<(), String> {
        let Some(m) = p.pm.as_mut() else {
            return Err("unpin_page: a plain pool".into());
        };
        if pg as usize >= m.total() || !m.pinned(pg) {
            return Err(format!("unpin_page: page {pg} isn't pinned"));
        }
        m.unpin(pg);
        Ok(())
    }

    /// Whether pages `a` and `b` hold the same bytes, every layer, K, V
    /// and q8 scales (tests and debug builds: two writers of one prefix
    /// block wrote the same bytes, docs/design/shared-prefix-pages.md §2).
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn same_page_bytes(&self, p: &CudaPool<'g>, a: u32, b: u32) -> Result<bool, String> {
        let Some(m) = &p.pm else {
            return Err("same_page_bytes: a plain pool".into());
        };
        if a as usize >= m.total() || b as usize >= m.total() {
            return Err(format!("same_page_bytes: pages {a}, {b} of {}", m.total()));
        }
        Ok(self.page_image(p, a)? == self.page_image(p, b)?)
    }

    /// Page `pg`'s rows of every per-layer array (`slot_bytes`' layout for
    /// one page), read back.
    #[cfg(any(test, debug_assertions))]
    fn page_image(&self, p: &CudaPool<'g>, pg: u32) -> Result<Vec<u8>, String> {
        let kvd = self.kv_dim();
        let rows: Vec<usize> = match p.c.mode {
            CacheKv::F16 => vec![kvd * 2],
            CacheKv::Q8 { group } => vec![kvd, kvd / group * 4],
        };
        let nl = self.layers.len();
        let total: usize = rows.iter().map(|r| 2 * nl * PAGE * r).sum();
        let out = self.gpu.alloc(total)?;
        let (np, r0) = (p.c.rows, pg as usize * PAGE);
        let (mut src_at, mut dst) = (0, 0);
        for row in rows {
            for a in 0..2 * nl {
                p.c.kv
                    .copy_into(src_at + (a * np + r0) * row, &out, dst, PAGE * row)?;
                dst += PAGE * row;
            }
            src_at += 2 * nl * np * row;
        }
        out.read()
    }

    /// `step_rows_hooked` after its checks.
    fn step_checked(
        &self,
        p: &mut CudaPool<'g>,
        rows: &[SeqRow],
        mut moe: Option<&mut MoeHook>,
        capture: bool,
    ) -> Result<Vec<RowOut>, String> {
        let nb = rows.len();
        // Greedy rows first, then the ones sampled on the device, then
        // those selected on the host (the order changes no row's bits).
        let kind = |r: &SeqRow| match r.head {
            RowHead::Argmax => 0,
            RowHead::Sample { spec, .. } if spec.k <= CAND_MAX => 1,
            RowHead::Sample { .. } => 2,
        };
        let mut order: Vec<usize> = (0..nb).collect();
        order.sort_by_key(|&i| kind(&rows[i]));
        let ng = rows.iter().filter(|r| kind(r) == 0).count();
        let ns = ng + rows.iter().filter(|r| kind(r) == 1).count();
        let tokens: Vec<u32> = order.iter().map(|&i| rows[i].token).collect();
        let at: Vec<RowAt> = order
            .iter()
            .map(|&i| RowAt {
                pos: rows[i].pos as u32,
                base: p.base(rows[i].slot) as u32,
            })
            .collect();
        // A masked row (constrained decoding) asks the device for CAND_MAX
        // and keeps the allowed ones (`sample::masked_prefix`).
        let sampled: Vec<(CandSpec, &[u32])> = order[ng..ns]
            .iter()
            .map(|&i| match rows[i].head {
                RowHead::Sample { spec, recent, mask } => match mask {
                    None => (spec, recent),
                    Some(_) => (
                        CandSpec {
                            k: CAND_MAX,
                            ..spec
                        },
                        recent,
                    ),
                },
                RowHead::Argmax => unreachable!(),
            })
            .collect();
        let kmax = sampled.iter().map(|s| s.0.k).max().unwrap_or(1);
        if !sampled.is_empty() {
            self.samp_upload_rows(&mut p.c, &sampled, kmax)?;
        }
        let tab = p.c.tab.as_ref().map(|t| t.len() / 4);
        let b = p.c.b.as_mut().expect("batch scratch");
        self.load_input(b, BatchIn::Tokens(&tokens))?;
        b.upload_rows(&at, tab)?;
        // The kernels: the step's graph (made on its first use).
        let c = &mut p.c;
        let mut pass = || {
            self.pass_hooked(
                c,
                BatchIn::Loaded(nb),
                Place::Rows,
                Head::Sample,
                Some((ng, ns)),
                0,
                &mut |_| Ok(()),
                moe.as_deref_mut(),
            )
        };
        if self.graphs && capture {
            let key = (nb, ng, ns);
            p.steps += 1;
            if !p.graphs.contains_key(&key) {
                if p.graphs.len() >= MAX_GRAPHS {
                    let lru = p
                        .graphs
                        .iter()
                        .min_by_key(|(_, (_, t))| *t)
                        .map(|(k, _)| *k);
                    p.graphs.remove(&lru.unwrap());
                }
                let mut made = self.gpu.capture(&mut pass);
                // Out of memory instantiating it (graphs are made lazily, and
                // other processes take VRAM after the pool was planned): the
                // other graphs' execs go, one retry, else this step runs kernel
                // by kernel (the same kernels in the same order: the same
                // bits). Never fatal: the engine would exit on it.
                if made.as_ref().is_err_and(|e| is_oom(e)) {
                    GRAPH_EVICTED.fetch_add(p.graphs.len() as u64, Relaxed);
                    p.graphs.clear();
                    made = self.gpu.capture(&mut pass);
                }
                match made {
                    Ok(g) => {
                        p.graphs.insert(key, (g, 0));
                    }
                    Err(e) if is_oom(&e) => {
                        GRAPH_EAGER.fetch_add(1, Relaxed);
                    }
                    Err(e) => return Err(e),
                }
            }
            match p.graphs.get_mut(&key) {
                Some((g, used)) => {
                    *used = p.steps;
                    // SAFETY: the graph's buffers are the pool's and the
                    // model's, both borrowed here; the pool owns the graph, and
                    // the buffers it captured are never reallocated while it
                    // lives (S is made at its largest in `pool`).
                    unsafe { g.launch()? };
                }
                None => pass()?,
            }
        } else {
            pass()?;
        }
        let mut out: Vec<Option<RowOut>> = vec![None; nb];
        let b = p.c.b.as_mut().expect("batch scratch");
        if ng > 0 {
            for (z, pick) in b.picks(ng)?.into_iter().enumerate() {
                out[order[z]] = Some(RowOut::Pick(pick));
            }
        }
        if ns > ng {
            let cs = self.samp_read(&mut p.c, kmax, self.vocab, ns - ng)?;
            for (j, c) in cs.into_iter().enumerate() {
                let (z, i) = (ng + j, order[ng + j]);
                let RowHead::Sample { spec, recent, mask } = rows[i].head else {
                    unreachable!()
                };
                let c = match mask {
                    None => {
                        let mut c = c;
                        c.truncate(spec.k);
                        c
                    }
                    Some(m) => match sample::masked_prefix(&c, spec.k, m) {
                        Some(c) => c,
                        None => {
                            // Too few allowed among the device's best: the
                            // row's logits decide, as `cands_masked` on them.
                            sample::MASK_FALLBACKS.fetch_add(1, Relaxed);
                            let mut l = self.step_row_logits(p, z)?;
                            sample::cands_masked(&mut l, &spec, recent, m)
                        }
                    },
                };
                out[i] = Some(RowOut::Cands(c));
            }
        }
        for (z, &i) in order.iter().enumerate().skip(ns) {
            let RowHead::Sample { spec, recent, mask } = rows[i].head else {
                unreachable!()
            };
            let mut l = self.step_row_logits(p, z)?;
            out[i] = Some(RowOut::Cands(match mask {
                None => sample::cands(&mut l, &spec, recent),
                Some(m) => sample::cands_masked(&mut l, &spec, recent, m),
            }));
        }
        Ok(out.into_iter().map(|o| o.expect("every row")).collect())
    }

    /// The logits of row `z` (in the step's order) of the step just run:
    /// the pool's scratch keeps every row's (`logits_rows`).
    fn step_row_logits(&self, p: &mut CudaPool<'g>, z: usize) -> Result<Vec<f32>, String> {
        let v = self.vocab;
        let b = p.c.b.as_ref().expect("batch scratch");
        if !b.logits_rows {
            return Err("a step row's logits: the scratch keeps one head launch's rows".into());
        }
        p.c.host_out.copy_from(&b.logits, z * v * 4, v * 4)?;
        let hb = &p.c.host_out.bytes_mut()?[..v * 4]; // waits for the step and copy
        Ok(hb
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
            .collect())
    }

    /// S for a step's sampled rows (in their order): the largest k,
    /// per-row penalties (sample.cu SP_PER_ROW) and penalty ids (row j's:
    /// the distinct tokens among the last `last_n` of its `recent`, as
    /// `sample::cands` takes them).
    fn samp_upload_rows(
        &self,
        c: &mut CudaCache<'g>,
        rows: &[(CandSpec, &[u32])],
        kmax: usize,
    ) -> Result<(), String> {
        assert!((1..=CAND_MAX).contains(&kmax));
        let nr = rows.len();
        let ids: Vec<Vec<u32>> = rows
            .iter()
            .map(|(spec, recent)| {
                if spec.penalty != 1.0 && spec.last_n > 0 {
                    sample::penalty_ids(recent, spec.last_n)
                } else {
                    Vec::new()
                }
            })
            .collect();
        let need = 4 + 4 + 2 * nr + ids.iter().map(Vec::len).sum::<usize>();
        let s = c.samp.as_mut().expect("a pool's sampling scratch");
        // Never past it: rows <= rows_max, ids per row <= min(ctx, vocab).
        if need > s.cap || nr > s.rows {
            return Err(format!(
                "S of {need} u32s for {nr} rows: past the pool's scratch"
            ));
        }
        let hb = s.host_s.bytes_mut()?;
        let mut put = |i: usize, v: u32| hb[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        s.params = None;
        put(0, 0);
        put(1, 0);
        // S, from u32 4 on.
        put(4, kmax as u32);
        put(5, SP_PER_ROW);
        put(6, nr as u32);
        put(7, 0);
        let base = 8 + 2 * nr;
        let mut off = 0;
        for (j, w) in ids.iter().enumerate() {
            let pen = if w.is_empty() { 1.0 } else { rows[j].0.penalty };
            put(8 + nr + j, pen.to_bits());
            for (i, &id) in w.iter().enumerate() {
                if id as usize >= self.vocab {
                    return Err(format!("token {id} out of range"));
                }
                put(base + off + i, id);
            }
            off += w.len();
            put(8 + j, off as u32);
        }
        s.host_s.copy_to(&s.s, 0, need * 4)
    }

    /// Point `c`, a view of `p` (`slot_view`), at slot `slot`'s rows. Its
    /// captured steps hold the old slot's addresses: they go (the next
    /// steps are captured again; the same kernels, so the same bits).
    pub(crate) fn retarget_view(
        &self,
        p: &CudaPool<'g>,
        c: &mut CudaCache<'g>,
        slot: usize,
    ) -> Result<(), String> {
        if !Rc::ptr_eq(&c.kv, &p.c.kv) || slot >= p.slots {
            return Err(format!("retarget: not a view of this pool, or slot {slot}"));
        }
        let paged = |t: &Option<Rc<DevBuf<'g>>>| t.as_ref().map(Rc::as_ptr);
        if paged(&c.tab) != paged(&p.c.tab) {
            return Err("retarget: a view of a paged pool takes its table only".into());
        }
        // Paged: the slot's first table entry; plain: its first row.
        let (at, now) = match p.pm {
            Some(_) => (&mut c.tab0, p.base(slot)),
            None => (&mut c.row0, slot * p.ctx),
        };
        if *at != now {
            *at = now;
            c.drop_graphs();
        }
        Ok(())
    }

    /// `BatchLm::adopt`: positions 0..n of `src` (a cache of this model,
    /// the pool's KV type) into slot `slot`, enqueued; the bytes copied (0:
    /// `src` is that slot's view).
    pub(crate) fn adopt_cache(
        &self,
        p: &mut CudaPool<'g>,
        slot: usize,
        src: &CudaCache<'g>,
        n: usize,
    ) -> Result<usize, String> {
        if slot >= p.slots || n > p.ctx || n > src.max_ctx {
            return Err(format!(
                "adopt: {n} positions into slot {slot} (pool {} x {})",
                p.slots, p.ctx
            ));
        }
        if src.mode != p.c.mode || src.net != self.id {
            return Err("adopt: a cache of another model or KV type".into());
        }
        if Rc::ptr_eq(&src.kv, &p.c.kv) && p.pm.is_some() {
            // A view of the paged pool: in place if it is this slot's (its
            // positions in the slot's pages, which `reserve` took).
            if src.tab0 != p.base(slot) {
                return Err(format!("adopt: another slot's view into slot {slot}"));
            }
            let held = p.pm.as_ref().map_or(0, |m| m.pages(slot).len());
            if held < PageMap::need(n) {
                return Err(format!(
                    "adopt: slot {slot} holds {held} pages, not {n} positions"
                ));
            }
            return Ok(0);
        }
        if src.tab.is_some() {
            return Err("adopt: a paged cache of another pool".into());
        }
        if Rc::ptr_eq(&src.kv, &p.c.kv) {
            // A view of the pool (`slot_view`): its rows are in place if
            // it is this slot's, and copying another slot's view's would
            // be a copy within the pool, which nothing needs.
            return match src.row0 == slot * p.ctx {
                true => Ok(0),
                false => Err(format!("adopt: another slot's view into slot {slot}")),
            };
        }
        let kvd = self.kv_dim();
        // (bytes per row, per layer K/V array rows) of each region: the
        // rows, then (q8) their scales.
        let regions: Vec<(usize, usize)> = match p.c.mode {
            CacheKv::F16 => vec![(kvd * 2, 0)],
            CacheKv::Q8 { group } => vec![(kvd, 0), (kvd / group * 4, 1)],
        };
        let nl = self.layers.len();
        // The copy reads src's rows from row 0: a plain cache, or a view of
        // another pool's slot 0.
        if src.row0 != 0 {
            return Err("adopt: a view of another pool's slot past 0".into());
        }
        // Runs of positions (first, first row in the pool, count): one,
        // or a page each through the table.
        let runs: Vec<(usize, usize, usize)> = match p.pm.is_some() {
            false => vec![(0, slot * p.ctx, n)],
            true => {
                let short = self.reserve(p, slot, n)?;
                if short > 0 {
                    return Err(format!("adopt: {short} KV pages short"));
                }
                let m = p.pm.as_ref().expect("paged");
                #[cfg(debug_assertions)]
                m.assert_writable(slot, 0, n);
                (0..n)
                    .step_by(PAGE)
                    .map(|t| (t, m.pages(slot)[t / PAGE] as usize * PAGE, PAGE.min(n - t)))
                    .collect()
            }
        };
        let (ns, np) = (src.rows, p.c.rows);
        let mut src_at = 0;
        let mut dst_at = 0;
        let mut copied = 0;
        for (row, _) in regions {
            for a in 0..2 * nl {
                for &(t, r, k) in &runs {
                    src.kv.copy_into(
                        src_at + (a * ns + t) * row,
                        &p.c.kv,
                        dst_at + (a * np + r) * row,
                        k * row,
                    )?;
                    copied += k * row;
                }
            }
            src_at += 2 * nl * ns * row;
            dst_at += 2 * nl * np * row;
        }
        Ok(copied)
    }
}

impl<'g> BatchLm for CudaQwen2<'g> {
    type Pool = CudaPool<'g>;

    fn new_pool(&self, slots: usize, ctx: usize) -> Result<CudaPool<'g>, String> {
        self.pool(slots, ctx)
    }

    fn new_pool_paged(
        &self,
        slots: usize,
        ctx: usize,
        pages: usize,
    ) -> Result<CudaPool<'g>, String> {
        self.pool_with(slots, ctx, Some(pages), pages::shuffle_env())
    }

    fn feed_slot(
        &self,
        pool: &mut CudaPool<'g>,
        slot: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        CudaQwen2::feed_slot(self, pool, slot, tokens, start)
    }

    fn step(&self, pool: &mut CudaPool<'g>, rows: &[SeqRow]) -> Result<Vec<RowOut>, StepError> {
        self.step_rows(pool, rows)
    }

    fn slot_cache(&self, pool: &CudaPool<'g>, slot: usize) -> Result<CudaCache<'g>, String> {
        self.slot_view_bare(pool, slot)
    }

    fn lend_scratch(&self, pool: &mut CudaPool<'g>, c: &mut CudaCache<'g>) -> Result<(), String> {
        CudaQwen2::lend_scratch(self, pool, c)
    }

    fn return_scratch(&self, pool: &mut CudaPool<'g>, c: &mut CudaCache<'g>) -> Result<(), String> {
        CudaQwen2::return_scratch(self, pool, c)
    }

    fn move_slot_cache(
        &self,
        pool: &CudaPool<'g>,
        cache: &mut CudaCache<'g>,
        slot: usize,
    ) -> Result<(), String> {
        self.retarget_view(pool, cache, slot)
    }

    fn adopt(
        &self,
        pool: &mut CudaPool<'g>,
        slot: usize,
        cache: &CudaCache<'g>,
        n: usize,
    ) -> Result<(), String> {
        self.adopt_cache(pool, slot, cache, n).map(|_| ())
    }

    fn pass_max(&self, pool: &CudaPool<'g>) -> usize {
        pool.pass_max()
    }

    fn reserve(&self, pool: &mut CudaPool<'g>, slot: usize, hi: usize) -> Result<usize, String> {
        CudaQwen2::reserve(self, pool, slot, hi)
    }

    fn release(&self, pool: &mut CudaPool<'g>, slot: usize, lo: usize) -> Result<(), String> {
        CudaQwen2::release(self, pool, slot, lo)
    }

    fn pages(&self, pool: &CudaPool<'g>) -> Option<PoolPages> {
        pool.page_info()
    }

    fn slot_pages(&self, pool: &CudaPool<'g>, slot: usize) -> Vec<u32> {
        pool.slot_pages(slot)
    }

    fn map_pages(&self, pool: &mut CudaPool<'g>, slot: usize, pages: &[u32]) -> Result<(), String> {
        CudaQwen2::map_pages(self, pool, slot, pages)
    }

    fn replace_pages(
        &self,
        pool: &mut CudaPool<'g>,
        slot: usize,
        swaps: &[(usize, u32)],
    ) -> Result<(), String> {
        CudaQwen2::replace_pages(self, pool, slot, swaps)
    }

    fn pin_page(&self, pool: &mut CudaPool<'g>, page: u32) -> Result<(), String> {
        CudaQwen2::pin_page(self, pool, page)
    }

    fn unpin_page(&self, pool: &mut CudaPool<'g>, page: u32) -> Result<(), String> {
        CudaQwen2::unpin_page(self, pool, page)
    }

    #[cfg(debug_assertions)]
    fn same_page_bytes(&self, pool: &CudaPool<'g>, a: u32, b: u32) -> Result<bool, String> {
        CudaQwen2::same_page_bytes(self, pool, a, b)
    }

    #[cfg(any(test, debug_assertions))]
    fn page_state(&self, pool: &CudaPool<'g>, page: u32) -> Option<(u32, bool)> {
        pool.page_state(page)
    }

    fn busy_pages(&self, pool: &CudaPool<'g>, busy: &[bool], mine: &[u32]) -> Option<usize> {
        pool.busy_pages(busy, mine)
    }

    fn excl_pages(&self, pool: &CudaPool<'g>, slot: usize) -> Option<usize> {
        pool.excl_pages(slot)
    }

    #[cfg(debug_assertions)]
    fn assert_writable(&self, pool: &CudaPool<'g>, slot: usize, lo: usize, hi: usize) {
        pool.assert_writable(slot, lo, hi)
    }

    #[cfg(debug_assertions)]
    fn check_pages(&self, pool: &CudaPool<'g>) {
        pool.check_pages()
    }
}

// A pool page (`pages::PAGE`, the attention block) and the RAM tier's /
// kvsave's page are the same positions: `Batch::restore` counts the pool's
// pages and the tier's as one unit, and `pool_page_io` moves one as the other.
const _: () = assert!(PAGE == crate::kvsave::PAGE);

impl<'g> CudaQwen2<'g> {
    /// Image bytes of one page of `p`'s slots (`PAGE` positions, every
    /// layer, kvsave's image layout: the RAM tier's page, `serve::tier`);
    /// None: no image (a split's GPU half, deepseek2's MLA cache).
    pub(crate) fn pool_page_bytes(&self, p: &CudaPool<'g>) -> Option<usize> {
        crate::kvsave::KvIo::kv_ident(self, &p.c)?;
        Some(PAGE * self.cache_row_bytes(&p.c))
    }

    /// Enqueue the copy of slot `slot`'s page `page` (positions
    /// `page * PAGE..` + PAGE, which it holds) to `host` at `at`, or
    /// (`to_dev`) from there into the slot: one strided copy per region, on
    /// the stream, so ordered before any later work (a feed, a step, a
    /// `release`'s table write and the reuse of its pages after it). Nothing
    /// numeric runs: the bytes are the slot's (`Rows::page`). Into the slot
    /// only a page it may write (`PageMap::writable`: a shared or indexed
    /// page is read only; debug builds check it, as they do the pool's
    /// feeds and steps; a single request's writes through a slot view
    /// aren't checked yet, C3's `lend_solo` range check).
    pub(crate) fn pool_page_io(
        &self,
        p: &CudaPool<'g>,
        slot: usize,
        page: usize,
        host: &mut HostBuf,
        at: usize,
        to_dev: bool,
    ) -> Result<(), String> {
        // Checked (#289): a page near usize::MAX is an Err, not a wrapped
        // end that passes, and (plain) a wrapped base in another slot's
        // rows. Past it, page * PAGE < p.ctx and slot * p.ctx < the rows.
        let end = page.checked_add(1).and_then(|n| n.checked_mul(PAGE));
        if slot >= p.slots || end.is_none_or(|e| e > p.ctx) {
            return Err(format!(
                "page {page} of slot {slot} (pool {} x {})",
                p.slots, p.ctx
            ));
        }
        let (base, tab) = match &p.pm {
            None => (slot * p.ctx + page * PAGE, None),
            Some(m) => match m.pages(slot).get(page) {
                Some(&pg) => {
                    #[cfg(debug_assertions)]
                    if to_dev {
                        m.assert_writable(slot, page * PAGE, (page + 1) * PAGE);
                    }
                    (0, Some(vec![pg]))
                }
                None => return Err(format!("slot {slot} holds no page {page}")),
            },
        };
        let rows = super::kvio::Rows {
            kv: &p.c.kv,
            max_ctx: p.c.rows,
            base,
            len: PAGE,
            tab,
            regions: self.kv_regions(p.c.mode),
            arrays: 2 * self.layers.len(),
        };
        rows.check(0, PAGE).map_err(|e| e.to_string())?;
        rows.page(host, at, 0, PAGE, to_dev)
    }

    /// `pool_page_io` of the physical page `id` of a paged pool, whichever
    /// slot holds it (a page evicted page by page: PR C's eviction hands
    /// the RAM tier page ids, not slot positions). Plain pools have none.
    /// `id` is live: held by a slot, or warm in the prefix index (so an
    /// evicted page is copied out before `unpin_page`, which may retire it
    /// and its bytes); written (`to_dev`) only while private. Debug builds
    /// check both (docs/design/shared-prefix-pages.md, the immutability rule).
    pub(crate) fn pool_page_id_io(
        &self,
        p: &CudaPool<'g>,
        id: u32,
        host: &mut HostBuf,
        at: usize,
        to_dev: bool,
    ) -> Result<(), String> {
        let Some(m) = &p.pm else {
            return Err("page ids: a plain pool has none".into());
        };
        if id as usize >= m.total() {
            return Err(format!("page {id} of {}", m.total()));
        }
        #[cfg(debug_assertions)]
        {
            assert!(
                m.refs(id) > 0 || m.pinned(id),
                "page {id} isn't live (free or retired): its bytes are no prefix's"
            );
            assert!(
                !to_dev || (m.refs(id) == 1 && !m.pinned(id)),
                "a write into page {id}: shared or indexed, read only"
            );
        }
        let rows = super::kvio::Rows {
            kv: &p.c.kv,
            max_ctx: p.c.rows,
            base: 0,
            len: PAGE,
            tab: Some(vec![id]),
            regions: self.kv_regions(p.c.mode),
            arrays: 2 * self.layers.len(),
        };
        rows.check(0, PAGE).map_err(|e| e.to_string())?;
        rows.page(host, at, 0, PAGE, to_dev)
    }
}

impl CudaPool<'_> {
    /// Slot `slot`'s first table entry (paged), or first row (plain): a
    /// `Place::Seq` / `RowAt` base.
    fn base(&self, slot: usize) -> usize {
        match &self.pm {
            Some(m) => slot * m.cap(),
            None => slot * self.ctx,
        }
    }

    /// Debug builds: the allocator's invariants hold and the device table
    /// is its mirror (a slot's entries its pages, then the sink).
    #[cfg(debug_assertions)]
    fn debug_tab(&self) {
        let (Some(m), Some(t)) = (&self.pm, &self.c.tab) else {
            return;
        };
        m.check();
        let tab: Vec<u32> = t.read().expect("the page table");
        for (s, row) in tab.chunks(m.cap()).enumerate() {
            let l = m.pages(s);
            assert_eq!(&row[..l.len()], l, "slot {s}'s table row");
            assert!(
                row[l.len()..].iter().all(|&e| e as usize == m.total()),
                "slot {s}'s table past its pages"
            );
        }
    }

    /// `BatchLm::pages`.
    pub fn page_info(&self) -> Option<PoolPages> {
        let m = self.pm.as_ref()?;
        Some(PoolPages {
            size: PAGE,
            free: m.free(),
            total: m.total(),
            held: (0..self.slots).map(|s| m.pages(s).len()).collect(),
        })
    }

    /// `BatchLm::busy_pages` (None: plain).
    pub fn busy_pages(&self, busy: &[bool], mine: &[u32]) -> Option<usize> {
        Some(self.pm.as_ref()?.busy_pages(busy, mine))
    }

    /// `BatchLm::excl_pages` (None: plain, or a slot past the pool's).
    pub fn excl_pages(&self, slot: usize) -> Option<usize> {
        let m = self.pm.as_ref().filter(|_| slot < self.slots)?;
        Some(m.excl(slot))
    }

    /// `BatchLm::assert_writable` (plain: nothing to check).
    #[cfg(debug_assertions)]
    pub fn assert_writable(&self, slot: usize, lo: usize, hi: usize) {
        if let Some(m) = &self.pm {
            m.assert_writable(slot, lo, hi);
        }
    }

    /// `BatchLm::check_pages`.
    #[cfg(debug_assertions)]
    pub fn check_pages(&self) {
        if let Some(m) = &self.pm {
            m.check();
        }
    }

    /// `BatchLm::page_state`: page `page`'s (refs, pinned).
    #[cfg(any(test, debug_assertions))]
    pub fn page_state(&self, page: u32) -> Option<(u32, bool)> {
        let m = self.pm.as_ref().filter(|m| (page as usize) < m.total())?;
        Some((m.refs(page), m.pinned(page)))
    }

    /// `BatchLm::slot_pages`: slot `slot`'s page ids in position order
    /// (plain, or a slot past the pool's: none).
    pub fn slot_pages(&self, slot: usize) -> Vec<u32> {
        match &self.pm {
            Some(m) if slot < self.slots => m.pages(slot).to_vec(),
            _ => Vec::new(),
        }
    }

    /// `BatchLm::pass_max`: the batch scratch's tokens (PREFILL_BATCH, or
    /// PLAN_BATCH when the bigger passes don't fit; `feed_slot` splits by it).
    pub fn pass_max(&self) -> usize {
        self.pass_max
    }

    /// Captured steps held (tests: a MoE pool's steps are captured only
    /// when every MoE layer is resident and nothing is profiled).
    #[cfg(test)]
    pub(crate) fn graphs_held(&self) -> usize {
        self.graphs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::Kernels;
    use crate::gguf::Model;
    use crate::sample::{SampleArgs, Sampler};

    /// Slot `slot`'s first `n` positions of every layer, as bytes (f16 K
    /// and V rows; q8 rows, then their scales).
    fn slot_bytes(net: &CudaQwen2, c: &CudaCache, base: usize, n: usize) -> Vec<u8> {
        let all: Vec<u8> = c.kv.read().unwrap();
        let kvd = net.kv_dim();
        let rows: Vec<usize> = match c.mode {
            CacheKv::F16 => vec![kvd * 2],
            CacheKv::Q8 { group } => vec![kvd, kvd / group * 4],
        };
        let mut out = Vec::new();
        let mut at = 0;
        for row in rows {
            for a in 0..2 * net.n_layers {
                let s = at + (a * c.rows + base) * row;
                out.extend_from_slice(&all[s..s + n * row]);
            }
            at += 2 * net.n_layers * c.rows * row;
        }
        out
    }

    /// The pool layouts the slot tests run on: plain rows
    /// (AXON_PAGED_KV=0), pages handed out in order, and shuffled pages
    /// (AXON_PAGE_SHUFFLE) with a few spare.
    #[derive(Clone, Copy, Debug)]
    enum Lay {
        Plain,
        Paged,
        Shuffled(u64),
    }

    const LAYS: [Lay; 3] = [Lay::Plain, Lay::Paged, Lay::Shuffled(0x5eed)];

    fn pool_of<'g>(net: &CudaQwen2<'g>, slots: usize, ctx: usize, lay: Lay) -> CudaPool<'g> {
        let pages = slots * ctx.div_ceil(PAGE);
        match lay {
            Lay::Plain => net.pool_with(slots, ctx, None, None),
            Lay::Paged => net.pool_with(slots, ctx, Some(pages), None),
            Lay::Shuffled(s) => net.pool_with(slots, ctx, Some(pages + 3), Some(s)),
        }
        .unwrap()
    }

    /// Slot `slot`'s first `n` positions of every layer (a paged slot's:
    /// those it holds pages for, at most n), gathered through its pages:
    /// `slot_bytes`' layout.
    fn pool_bytes(net: &CudaQwen2, p: &CudaPool, slot: usize, n: usize) -> Vec<u8> {
        let Some(m) = &p.pm else {
            return slot_bytes(net, &p.c, slot * p.ctx, n);
        };
        let pages = m.pages(slot);
        let n = n.min(pages.len() * PAGE);
        let all: Vec<u8> = p.c.kv.read().unwrap();
        let (c, kvd) = (&p.c, net.kv_dim());
        let rows: Vec<usize> = match c.mode {
            CacheKv::F16 => vec![kvd * 2],
            CacheKv::Q8 { group } => vec![kvd, kvd / group * 4],
        };
        let mut out = Vec::new();
        let mut at = 0;
        for row in rows {
            for a in 0..2 * net.n_layers {
                for t in (0..n).step_by(PAGE) {
                    let r = pages[t / PAGE] as usize * PAGE;
                    let s = at + (a * c.rows + r) * row;
                    out.extend_from_slice(&all[s..s + PAGE.min(n - t) * row]);
                }
            }
            at += 2 * net.n_layers * c.rows * row;
        }
        out
    }

    /// Prompt-like ids: a mix of a few repeats (the penalty bites) and
    /// spread-out ids.
    fn ids(n: usize, seed: u32, vocab: usize) -> Vec<u32> {
        let mut s = seed | 1;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                if i % 5 == 3 {
                    (s % 50) + 100
                } else {
                    s % (vocab as u32 - 300) + 200
                }
            })
            .collect()
    }

    fn models() -> Vec<Model> {
        [crate::testutil::model(), crate::testutil::qwen3_model()]
            .into_iter()
            .flatten()
            .collect()
    }

    fn sampler(top_k: usize, penalty: f32, seed: u64) -> Sampler {
        let a = SampleArgs {
            temp: Some(0.9),
            top_k: Some(top_k),
            repeat_penalty: Some(penalty),
            repeat_last_n: Some(48),
            seed: Some(seed),
            ..Default::default()
        };
        Sampler::new(a.resolve(0.8).unwrap())
    }

    /// Checkpoint 1: a step of nb rows of one slot (consecutive positions:
    /// a verify pass in a pool) == `verify_cands` / `verify_argmax` on a
    /// plain cache, candidates and picks bit for bit, and the slot's KV
    /// bytes == the cache's; on f16 and q8 caches, qwen2 and qwen3.
    #[test]
    fn pool_rows_of_one_slot_match_verify() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 160;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let v = net.vocab;
                let prompt = ids(61, 7, v);
                let cases = LAYS
                    .iter()
                    .flat_map(|&l| [(1usize, 0usize), (5, 2), (16, 1)].map(|x| (l, x)));
                for (lay, (nb, slot)) in cases {
                    let toks = ids(nb, 99 + nb as u32, v);
                    let start = prompt.len();
                    let mut recent = prompt.clone();
                    recent.extend_from_slice(&toks);
                    let spec = CandSpec {
                        k: 40,
                        penalty: 1.2,
                        last_n: 64,
                    };
                    // Reference: a plain cache.
                    let mut c = net.new_cache(ctx);
                    net.feed_batch(&prompt, 0, &mut c);
                    let want_c = net.verify_cands(&toks, start, &mut c, &spec, &recent);
                    let want_g = net.verify_argmax(&toks, start, &mut c);
                    let want_kv = slot_bytes(&net, &c, 0, start + nb);
                    // The pool: the same prompt in `slot`, then one step.
                    let mut p = pool_of(&net, 3, ctx, lay);
                    net.feed_slot(&mut p, slot, &prompt, 0).unwrap();
                    let n = recent.len();
                    let rows: Vec<SeqRow> = (0..nb)
                        .map(|b| SeqRow {
                            token: toks[b],
                            pos: start + b,
                            slot,
                            head: RowHead::Sample {
                                spec,
                                recent: &recent[..n - nb + b + 1],
                                mask: None,
                            },
                        })
                        .collect();
                    let got = net.step_rows(&mut p, &rows).unwrap();
                    let what = format!("{} {kv:?} {lay:?} nb {nb} slot {slot}", m.arch);
                    for (b, o) in got.iter().enumerate() {
                        assert_eq!(*o, RowOut::Cands(want_c[b].clone()), "{what} row {b}");
                        if let RowOut::Cands(c) = o {
                            let bits = |c: &[Cand]| -> Vec<(u32, u32)> {
                                c.iter().map(|c| (c.logit.to_bits(), c.id)).collect()
                            };
                            assert_eq!(bits(c), bits(&want_c[b]), "{what} row {b} bits");
                        }
                    }
                    assert!(
                        pool_bytes(&net, &p, slot, start + nb) == want_kv,
                        "{what}: KV bytes"
                    );
                    // Greedy rows (argmax_b), the same positions again (rows
                    // rewritten with the same bits).
                    let rows: Vec<SeqRow> = rows
                        .iter()
                        .map(|r| SeqRow {
                            head: RowHead::Argmax,
                            ..*r
                        })
                        .collect();
                    let got = net.step_rows(&mut p, &rows).unwrap();
                    let want: Vec<RowOut> = want_g.iter().map(|&t| RowOut::Pick(t)).collect();
                    assert_eq!(got, want, "{what}: greedy");
                    assert!(
                        pool_bytes(&net, &p, slot, start + nb) == want_kv,
                        "{what}: KV bytes after the greedy step"
                    );
                }
            }
        }
    }

    /// One request's head in the slot tests.
    #[derive(Clone, Copy)]
    enum Kind {
        Greedy,
        /// top_k, repeat penalty, seed.
        Sampled(usize, f32, u64),
    }

    /// The request's tokens and per-step results run alone through `Lm`
    /// (`forward_argmax` / `forward_cands`, the decode step), and the
    /// cache's KV bytes after it.
    fn solo(
        net: &CudaQwen2,
        ctx: usize,
        prompt: &[u32],
        kind: Kind,
        steps: usize,
    ) -> (Vec<RowOut>, Vec<u32>, Vec<u8>) {
        let mut c = net.new_cache(ctx);
        let n = prompt.len();
        if n > 1 {
            net.feed_batch(&prompt[..n - 1], 0, &mut c);
        }
        let mut hist = prompt.to_vec();
        let mut sm = match kind {
            Kind::Greedy => None,
            Kind::Sampled(k, pen, seed) => Some(sampler(k, pen, seed)),
        };
        let mut outs = Vec::new();
        for _ in 0..steps {
            let (tok, pos) = (hist[hist.len() - 1], hist.len() - 1);
            let (o, next) = match sm.as_mut() {
                None => {
                    let t = net.forward_argmax(tok, pos, &mut c);
                    (RowOut::Pick(t), t)
                }
                Some(s) => {
                    let spec = s.cfg.spec();
                    let cs = net.forward_cands(tok, pos, &mut c, &spec, &hist);
                    let t = s.pick(&cs);
                    (RowOut::Cands(cs), t)
                }
            };
            outs.push(o);
            hist.push(next);
        }
        let kv = slot_bytes(net, &c, 0, hist.len() - 1);
        (outs, hist, kv)
    }

    /// Checkpoints 2 and 3: requests of different lengths in slots taken in
    /// a shuffled order, rows in a different shuffled order every step,
    /// greedy and sampled (penalties and k per row, one with top_k off: the
    /// host selects) mixed, one request handed over from a plain cache
    /// (`adopt`) partway, one joining late: every request's results and
    /// tokens == running it alone, and each slot's KV bytes == its solo
    /// cache's; f16 and q8, qwen2 and qwen3.
    #[test]
    fn pool_steps_match_solo_in_any_order() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        let kinds = [
            Kind::Greedy,
            Kind::Sampled(40, 1.1, 1),
            Kind::Sampled(1, 1.0, 2),
            Kind::Sampled(256, 1.3, 3),
            Kind::Greedy,
            Kind::Sampled(0, 1.05, 4),
        ];
        let lens = [5usize, 37, 70, 1, 100, 23];
        let steps = 24;
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 160;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let v = net.vocab;
                let nr = kinds.len();
                let prompts: Vec<Vec<u32>> =
                    (0..nr).map(|i| ids(lens[i], 1000 + i as u32, v)).collect();
                let refs: Vec<_> = (0..nr)
                    .map(|i| solo(&net, ctx, &prompts[i], kinds[i], steps))
                    .collect();
                // The handed-over request runs alone in a plain cache
                // (adopt copies its rows), or in a view of its slot
                // (`slot_view`, as serve's: adopt copies nothing).
                let cases = LAYS.iter().flat_map(|&l| [(l, false), (l, true)]);
                for (lay, via_view) in cases {
                    let slots = nr + 1;
                    let mut p = pool_of(&net, slots, ctx, lay);
                    let mut perm = 0x9e37_79b9u32;
                    let mut rnd = |n: usize| {
                        perm ^= perm << 13;
                        perm ^= perm >> 17;
                        perm ^= perm << 5;
                        perm as usize % n
                    };
                    // Slot of each request: a shuffle of the slots.
                    let mut slot_of: Vec<usize> = (0..slots).collect();
                    for i in (1..slots).rev() {
                        slot_of.swap(i, rnd(i + 1));
                    }
                    // Request 1 starts alone in a plain cache (5 steps), then
                    // is adopted; request 5 joins at step 9.
                    let (handed, late, handed_at, late_at) = (1usize, 5usize, 5usize, 9usize);
                    let mut hist: Vec<Vec<u32>> = prompts.clone();
                    let mut sms: Vec<Option<Sampler>> = kinds
                        .iter()
                        .map(|k| match *k {
                            Kind::Greedy => None,
                            Kind::Sampled(k, pen, seed) => Some(sampler(k, pen, seed)),
                        })
                        .collect();
                    let mut done = vec![0usize; nr];
                    // The handed-over request's first steps, alone.
                    let mut c = match via_view {
                        false => net.new_cache(ctx),
                        true => {
                            // The `Lm` calls take no pages: reserved first.
                            let n = prompts[handed].len() + handed_at;
                            assert_eq!(net.reserve(&mut p, slot_of[handed], n), Ok(0));
                            net.slot_view(&p, slot_of[handed]).unwrap()
                        }
                    };
                    {
                        let h = &mut hist[handed];
                        let n = h.len();
                        net.feed_batch(&h[..n - 1], 0, &mut c);
                        for _ in 0..handed_at {
                            let (tok, pos) = (h[h.len() - 1], h.len() - 1);
                            let s = sms[handed].as_mut().unwrap();
                            let spec = s.cfg.spec();
                            let cs = net.forward_cands(tok, pos, &mut c, &spec, h);
                            assert_eq!(RowOut::Cands(cs.clone()), refs[handed].0[done[handed]]);
                            h.push(s.pick(&cs));
                            done[handed] += 1;
                        }
                    }
                    for i in 0..nr {
                        if i != handed && i != late {
                            let n = prompts[i].len();
                            net.feed_slot(&mut p, slot_of[i], &prompts[i][..n - 1], 0)
                                .unwrap();
                        }
                    }
                    for step in 0..steps + late_at {
                        if step == 2 {
                            let n = hist[handed].len() - 1;
                            let copied = net.adopt_cache(&mut p, slot_of[handed], &c, n).unwrap();
                            assert_eq!(copied == 0, via_view, "adopt copies iff not a view");
                        }
                        if step == late_at {
                            let n = prompts[late].len();
                            net.feed_slot(&mut p, slot_of[late], &prompts[late][..n - 1], 0)
                                .unwrap();
                        }
                        let mut live: Vec<usize> = (0..nr)
                            .filter(|&i| done[i] < steps)
                            .filter(|&i| i != handed || step >= 2)
                            .filter(|&i| i != late || step >= late_at)
                            .collect();
                        for i in (1..live.len()).rev() {
                            live.swap(i, rnd(i + 1));
                        }
                        if live.is_empty() {
                            break;
                        }
                        let specs: Vec<Option<CandSpec>> = live
                            .iter()
                            .map(|&i| sms[i].as_ref().map(|s| s.cfg.spec()))
                            .collect();
                        let rows: Vec<SeqRow> = live
                            .iter()
                            .zip(&specs)
                            .map(|(&i, spec)| {
                                let h = &hist[i];
                                SeqRow {
                                    token: h[h.len() - 1],
                                    pos: h.len() - 1,
                                    slot: slot_of[i],
                                    head: match spec {
                                        None => RowHead::Argmax,
                                        Some(spec) => RowHead::Sample {
                                            spec: *spec,
                                            recent: &h[h.len() - spec.last_n.clamp(1, h.len())..],
                                            mask: None,
                                        },
                                    },
                                }
                            })
                            .collect();
                        let outs = net.step_rows(&mut p, &rows).unwrap();
                        for (&i, o) in live.iter().zip(outs) {
                            let what = format!(
                                "{} {kv:?} {lay:?} view {via_view} request {i} step {}",
                                m.arch, done[i]
                            );
                            assert_eq!(o, refs[i].0[done[i]], "{what}");
                            let next = match (&o, sms[i].as_mut()) {
                                (RowOut::Pick(t), None) => *t,
                                (RowOut::Cands(cs), Some(s)) => s.pick(cs),
                                _ => panic!("{what}: a result of another head"),
                            };
                            hist[i].push(next);
                            done[i] += 1;
                        }
                    }
                    for i in 0..nr {
                        let what = format!("{} {kv:?} {lay:?} view {via_view} request {i}", m.arch);
                        assert_eq!(done[i], steps, "{what}");
                        assert_eq!(hist[i], refs[i].1, "{what}: tokens");
                        let n = hist[i].len() - 1;
                        assert!(
                            pool_bytes(&net, &p, slot_of[i], n) == refs[i].2,
                            "{what}: KV bytes"
                        );
                    }
                }
            }
        }
    }

    /// `slot_view_matches_a_cache`'s calls on cache `c`: its picks.
    fn run<'g>(net: &CudaQwen2<'g>, prompt: &[u32], c: &mut CudaCache<'g>) -> Vec<u32> {
        assert!(
            prompt.len() >= 90,
            "run takes a prompt of at least 90 tokens"
        );
        let mut out = Vec::new();
        net.feed_batch(&prompt[..60], 0, c);
        let mut h = prompt[..61].to_vec();
        for _ in 0..12 {
            let t = net.forward_argmax(h[h.len() - 1], h.len() - 1, c);
            out.push(t);
            h.push(t);
        }
        // A drafting pass: the last pick, then guesses (most of them
        // wrong).
        let mut guess = vec![h[h.len() - 1]];
        guess.extend_from_slice(&prompt[61..68]);
        let v = net.verify_argmax(&guess, h.len() - 1, c);
        assert!(
            v.iter().zip(&guess[1..]).any(|(a, b)| a != b),
            "a guess is rejected"
        );
        out.extend_from_slice(&v);
        // Back to the prompt's prefix (reuse of 40 rows), the rest fed
        // again.
        net.feed_batch(&prompt[40..89], 40, c);
        out.push(net.forward_argmax(prompt[89], 89, c));
        out
    }

    /// Views and tables: `set_tab` (tests' tables) refuses a view and a
    /// pool with a live view; a plain pool's view never gets a table
    /// (`retarget_view` refuses one); a paged pool's view shares the pool's
    /// table from its slot's first entry, and `retarget_view` moves it.
    #[test]
    fn paged_views_refused() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let net = CudaQwen2::with_kv(&g, &km, &m, 128, CacheKv::F16, false).unwrap();
        let p = pool_of(&net, 2, 128, Lay::Plain);
        for slot in [0, 1] {
            let mut v = net.slot_view(&p, slot).unwrap();
            let t = g.upload(&[0u32, 1]).unwrap();
            let set = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| v.set_tab(Some(t))));
            assert!(set.is_err(), "set_tab on slot {slot}'s view");
            v.tab = Some(Rc::new(g.upload(&[0u32, 1]).unwrap()));
            assert!(
                net.retarget_view(&p, &mut v, 1 - slot).is_err(),
                "retarget of a paged view of a plain pool"
            );
        }
        let mut p = pool_of(&net, 2, 128, Lay::Plain);
        {
            let _v = net.slot_view(&p, 0).unwrap();
            let t = g.upload(&[0u32, 1, 2, 3]).unwrap();
            let set =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.c.set_tab(Some(t))));
            assert!(set.is_err(), "set_tab on a pool with a live view");
        }
        let p = pool_of(&net, 2, 128, Lay::Paged);
        let mut v = net.slot_view(&p, 1).unwrap();
        assert!(Rc::ptr_eq(
            v.tab.as_ref().unwrap(),
            p.c.tab.as_ref().unwrap()
        ));
        assert_eq!((v.tab0, v.row0, v.max_ctx), (2, 0, 128));
        net.retarget_view(&p, &mut v, 0).unwrap();
        assert_eq!(v.tab0, 0);
        let t = g.upload(&[0u32, 1]).unwrap();
        let set = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| v.set_tab(Some(t))));
        assert!(set.is_err(), "set_tab on a paged pool's view");
        let mut plain = net
            .slot_view(&pool_of(&net, 2, 128, Lay::Plain), 0)
            .unwrap();
        assert!(net.retarget_view(&p, &mut plain, 1).is_err());
    }

    /// A view of a slot (`slot_view`, serve's single-request cache) runs
    /// the one-sequence calls as a cache of its own: prefill, the decode
    /// step (its graphs), a verify pass with rejected guesses (drafting),
    /// and a prefix reuse fed again at a position: the same picks, and the
    /// slot's KV bytes == the plain cache's; the other slots stay as they
    /// were; `adopt_cache` of it into its slot copies nothing, into another
    /// slot is refused. f16 and q8, qwen2 and qwen3.
    #[test]
    fn slot_view_matches_a_cache() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 192;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let prompt = ids(90, 77, net.vocab);
                let mut plain = net.new_cache(ctx);
                let want = run(&net, &prompt, &mut plain);
                let want_kv = slot_bytes(&net, &plain, 0, 90);
                let slots = 3;
                for lay in LAYS {
                    let mut p = pool_of(&net, slots, ctx, lay);
                    let other = ids(30, 5, net.vocab);
                    net.feed_slot(&mut p, 2, &other, 0).unwrap();
                    let other_kv = pool_bytes(&net, &p, 2, 30);
                    assert!(pool_bytes(&net, &p, 2, 30) == other_kv);
                    let mut row = Vec::new();
                    net.save_kv(&plain, 0, 90, &mut row).unwrap();
                    let mut moved: Option<CudaCache> = None;
                    for slot in [0, 1] {
                        let what = format!("{} {kv:?} {lay:?} slot {slot}", m.arch);
                        // The `Lm` calls take no pages: the slot's, reserved.
                        assert_eq!(net.reserve(&mut p, slot, ctx), Ok(0), "{what}");
                        // Every other slot's rows, whole, before the view runs.
                        let others: Vec<(usize, Vec<u8>)> = (0..slots)
                            .filter(|&o| o != slot)
                            .map(|o| (o, pool_bytes(&net, &p, o, ctx)))
                            .collect();
                        // Slot 0's view, then the same view pointed at slot 1
                        // (`retarget_view`: its graphs captured again).
                        let mut c = match moved.take() {
                            None => net.slot_view(&p, slot).unwrap(),
                            Some(mut c) => {
                                net.retarget_view(&p, &mut c, slot).unwrap();
                                c
                            }
                        };
                        assert_eq!(run(&net, &prompt, &mut c), want, "{what}: picks");
                        assert!(
                            pool_bytes(&net, &p, slot, 90) == want_kv,
                            "{what}: KV bytes"
                        );
                        for (o, b) in &others {
                            assert!(
                                pool_bytes(&net, &p, *o, ctx) == *b,
                                "{what}: slot {o}'s bytes"
                            );
                        }
                        assert_eq!(net.adopt_cache(&mut p, slot, &c, 90), Ok(0), "{what}");
                        assert!(pool_bytes(&net, &p, slot, 90) == want_kv, "{what}");
                        assert!(net.adopt_cache(&mut p, 2, &c, 90).is_err(), "{what}");
                        // kvsave's rows of a view: the slot's, and no further.
                        let mut img = Vec::new();
                        net.save_kv(&c, 0, 90, &mut img).unwrap();
                        assert!(img == row, "{what}: saved image");
                        net.save_kv(&c, 0, ctx, &mut Vec::new()).unwrap();
                        assert!(
                            net.save_kv(&c, 0, ctx + 1, &mut Vec::new()).is_err(),
                            "{what}"
                        );
                        assert!(
                            net.save_kv(&c, ctx, ctx + 1, &mut Vec::new()).is_err(),
                            "{what}"
                        );
                        let big = vec![0u8; img.len() * 4];
                        assert!(
                            net.load_kv(&mut c, ctx - 10, ctx + 10, &mut &big[..])
                                .is_err(),
                            "{what}: load past the slot"
                        );
                        moved = Some(c);
                    }
                    assert!(net.slot_view(&p, slots).is_err());
                    // A plain cache's adopt copies its rows (what the view's
                    // count of 0 is told apart from).
                    assert!(net.adopt_cache(&mut p, 2, &plain, 90).unwrap() > 0);
                    assert!(pool_bytes(&net, &p, 2, 90) == want_kv);
                }
            }
        }
    }

    /// `t` fed into slot `slot` from position `at` in uneven chunks
    /// (`chunk` first).
    fn feed_chunks<'g>(
        net: &CudaQwen2<'g>,
        p: &mut CudaPool<'g>,
        slot: usize,
        t: &[u32],
        at: usize,
        chunk: usize,
    ) {
        let mut i = 0;
        for n in [chunk, 1, 64, 63, 200].iter().cycle() {
            let e = (i + n).min(t.len());
            net.feed_slot(p, slot, &t[i..e], at + i).unwrap();
            i = e;
            if i == t.len() {
                break;
            }
        }
    }

    /// 8 greedy decode steps on `c` from token `t` at `pos`.
    fn cont<'g>(net: &CudaQwen2<'g>, c: &mut CudaCache<'g>, mut t: u32, pos: usize) -> Vec<u32> {
        (0..8)
            .map(|i| {
                t = net.forward_argmax(t, pos + i, c);
                t
            })
            .collect()
    }

    /// Paged pool life (spec §3.1.2), four model families (gemma3: head
    /// 256, the split kernel, its 512-position window across pages), over
    /// shuffled pages: prompts fed in uneven chunks, a slot's pages
    /// released and taken by another, a prefix kept and the rest fed again,
    /// then steps of both slots: results, tokens and KV bytes == running
    /// each alone. Out of pages: `reserve` says how many are short and
    /// takes none, `feed_slot` and `step_rows` refuse before any work.
    #[test]
    fn paged_release_refeed_four_families() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ms: Vec<Model> = [
            crate::testutil::model(),
            crate::testutil::qwen3_model(),
            crate::testutil::llama_model(),
            crate::testutil::gemma3_model(),
        ]
        .into_iter()
        .flatten()
        .collect();
        let (ctx, steps) = (768usize, 6usize);
        for m in ms {
            let kvs: &[CacheKv] = match m.arch.as_str() {
                "qwen2" => &[CacheKv::F16, CacheKv::Q8 { group: 0 }],
                _ => &[CacheKv::F16],
            };
            for &kv in kvs {
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let v = net.vocab;
                let what = format!("{} {kv:?}", m.arch);
                let (a, b, c) = (ids(601, 11, v), ids(300, 12, v), ids(421, 13, v));
                let ref_a = solo(&net, ctx, &a, Kind::Greedy, steps);
                let ref_c = solo(&net, ctx, &c, Kind::Greedy, steps);
                // A's 10 pages + C's 7 + one each to grow, and 2 spare.
                let need = PageMap::need(601 + steps) + PageMap::need(421 + steps);
                let mut p = net.pool_with(3, ctx, Some(need + 2), Some(0xfeed)).unwrap();
                feed_chunks(&net, &mut p, 0, &a[..600], 0, 37);
                feed_chunks(&net, &mut p, 1, &b, 0, 100);
                // Slot 1 gone: C takes its pages; A keeps 200 and refeeds.
                net.release(&mut p, 1, 0).unwrap();
                feed_chunks(&net, &mut p, 2, &c[..420], 0, 129);
                net.release(&mut p, 0, 200).unwrap();
                assert_eq!(p.page_info().unwrap().held[0], 4, "{what}");
                feed_chunks(&net, &mut p, 0, &a[200..600], 200, 65);
                // Out of pages.
                let before = p.page_info().unwrap();
                let short = net.reserve(&mut p, 1, ctx).unwrap();
                assert_eq!(short, PageMap::need(ctx) - before.free, "{what}");
                assert_eq!(p.page_info().unwrap(), before, "{what}: nothing taken");
                assert!(net.feed_slot(&mut p, 1, &b, 0).is_err(), "{what}");
                assert_eq!(p.page_info().unwrap(), before, "{what}");
                let mut hist = [a.clone(), c.clone()];
                for step in 0..steps {
                    let rows: Vec<SeqRow> = [(0usize, 0usize), (1, 2)]
                        .iter()
                        .map(|&(i, slot)| SeqRow {
                            token: hist[i][hist[i].len() - 1],
                            pos: hist[i].len() - 1,
                            slot,
                            head: RowHead::Argmax,
                        })
                        .collect();
                    let outs = net.step_rows(&mut p, &rows).unwrap();
                    for (i, o) in outs.into_iter().enumerate() {
                        let r = [&ref_a, &ref_c][i];
                        assert_eq!(o, r.0[step], "{what} request {i} step {step}");
                        let RowOut::Pick(t) = o else { unreachable!() };
                        hist[i].push(t);
                    }
                }
                assert_eq!(hist[0], ref_a.1, "{what}: tokens");
                assert_eq!(hist[1], ref_c.1, "{what}: tokens");
                assert!(
                    pool_bytes(&net, &p, 0, 600 + steps) == ref_a.2,
                    "{what}: A's KV"
                );
                assert!(
                    pool_bytes(&net, &p, 2, 420 + steps) == ref_c.2,
                    "{what}: C's KV"
                );
                // A step whose row needs a page none is free for: refused.
                let free = p.page_info().unwrap().free;
                let hog = net.reserve(&mut p, 1, free * PAGE).unwrap();
                assert_eq!(hog, 0, "{what}");
                let row = SeqRow {
                    token: 5,
                    pos: free * PAGE,
                    slot: 1,
                    head: RowHead::Argmax,
                };
                let before = p.page_info().unwrap();
                assert!(
                    matches!(net.step_rows(&mut p, &[row]), Err(StepError::Input(_))),
                    "{what}: a step past the pages"
                );
                assert_eq!(p.page_info().unwrap(), before, "{what}");
            }
        }
    }

    /// Steps of greedy rows for `(slot, hist)` pairs, `steps` times, each
    /// result checked against its solo reference; the tokens grow `hist`.
    fn steps_vs_solo<'g>(
        net: &CudaQwen2<'g>,
        p: &mut CudaPool<'g>,
        reqs: &mut [(usize, Vec<u32>)],
        refs: &[&(Vec<RowOut>, Vec<u32>, Vec<u8>)],
        steps: usize,
        what: &str,
    ) {
        for step in 0..steps {
            let rows: Vec<SeqRow> = reqs
                .iter()
                .map(|(slot, h)| SeqRow {
                    token: h[h.len() - 1],
                    pos: h.len() - 1,
                    slot: *slot,
                    head: RowHead::Argmax,
                })
                .collect();
            let outs = net.step_rows(p, &rows).unwrap();
            for (i, o) in outs.into_iter().enumerate() {
                assert_eq!(o, refs[i].0[step], "{what}: request {i} step {step}");
                let RowOut::Pick(t) = o else { unreachable!() };
                reqs[i].1.push(t);
            }
        }
        for (i, (_, h)) in reqs.iter().enumerate() {
            assert_eq!(*h, refs[i].1, "{what}: request {i}'s tokens");
        }
    }

    /// Shared prefix pages (docs/design/shared-prefix-pages.md §5.2), four model
    /// families (gemma3: the shared prefix is longer than its 512-position
    /// window, so the window spans shared and private pages), f16 and q8,
    /// over shuffled pages: A is fed in uneven chunks and its whole pages
    /// below B's divergence (600, mid-page) are pinned and mapped into B's
    /// slot; B feeds only its own positions from that page on. Then steps
    /// of both: results, tokens and KV bytes == each alone, and the shared
    /// pages' bytes never change (immutable). Both released: the pinned
    /// pages stay (warm), a third prompt maps them and == alone too.
    /// Everything given back: every page free.
    #[test]
    fn shared_pages_match_solo_four_families() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ms: Vec<Model> = [
            crate::testutil::model(),
            crate::testutil::qwen3_model(),
            crate::testutil::llama_model(),
            crate::testutil::gemma3_model(),
        ]
        .into_iter()
        .flatten()
        .collect();
        let (ctx, steps, common) = (1024usize, 6usize, 600usize);
        for m in ms {
            let kvs: &[CacheKv] = match m.arch.as_str() {
                "qwen2" => &[CacheKv::F16, CacheKv::Q8 { group: 0 }],
                _ => &[CacheKv::F16],
            };
            for &kv in kvs {
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let v = net.vocab;
                let what = format!("{} {kv:?}", m.arch);
                let a = ids(700, 31, v);
                let mut b = a[..common].to_vec();
                b.extend(ids(200, 32, v));
                let mut c = a[..640].to_vec();
                c.extend(ids(100, 33, v));
                let (ref_a, ref_b, ref_c) = (
                    solo(&net, ctx, &a, Kind::Greedy, steps),
                    solo(&net, ctx, &b, Kind::Greedy, steps),
                    solo(&net, ctx, &c, Kind::Greedy, steps),
                );
                let total = 3 * ctx.div_ceil(PAGE);
                let mut p = net.pool_with(3, ctx, Some(total), Some(0x5a7e)).unwrap();
                feed_chunks(&net, &mut p, 0, &a[..a.len() - 1], 0, 37);
                // Whole pages below min(common, len_b - 1): 9 (576 positions).
                let k = common / PAGE;
                let shared: Vec<u32> = p.pm.as_ref().unwrap().pages(0)[..k].to_vec();
                for &pg in &shared {
                    net.pin_page(&mut p, pg).unwrap();
                }
                let before: Vec<Vec<u8>> = shared
                    .iter()
                    .map(|&pg| net.page_image(&p, pg).unwrap())
                    .collect();
                net.map_pages(&mut p, 1, &shared).unwrap();
                let (pg, m) = (p.page_info().unwrap(), p.pm.as_ref().unwrap());
                assert_eq!(
                    (pg.held[1], m.excl(1), m.excl(0)),
                    (k, 0, a.len().div_ceil(PAGE) - k),
                    "{what}"
                );
                for &s in &shared {
                    assert_eq!(net.page_state(&p, s), Some((2, true)), "{what}");
                }
                let own = p.pm.as_ref().unwrap().pages(0)[k];
                assert_eq!(net.page_state(&p, own), Some((1, false)), "{what}");
                assert_eq!(net.page_state(&p, total as u32), None, "{what}");
                feed_chunks(&net, &mut p, 1, &b[k * PAGE..b.len() - 1], k * PAGE, 50);
                let mut reqs = [(0usize, a.clone()), (1, b.clone())];
                steps_vs_solo(&net, &mut p, &mut reqs, &[&ref_a, &ref_b], steps, &what);
                assert!(
                    pool_bytes(&net, &p, 0, a.len() - 1 + steps) == ref_a.2,
                    "{what}: A's KV"
                );
                assert!(
                    pool_bytes(&net, &p, 1, b.len() - 1 + steps) == ref_b.2,
                    "{what}: B's KV"
                );
                for (i, &pg) in shared.iter().enumerate() {
                    assert!(
                        net.page_image(&p, pg).unwrap() == before[i],
                        "{what}: shared page {i} changed"
                    );
                }
                // Both gone: the pinned pages stay, warm; C maps them.
                net.release(&mut p, 0, 0).unwrap();
                net.release(&mut p, 1, 0).unwrap();
                let (pg, m) = (p.page_info().unwrap(), p.pm.as_ref().unwrap());
                assert_eq!((m.warm(), pg.free), (k, total - k), "{what}");
                assert_eq!(net.page_state(&p, shared[0]), Some((0, true)), "{what}");
                net.map_pages(&mut p, 2, &shared).unwrap();
                feed_chunks(&net, &mut p, 2, &c[k * PAGE..c.len() - 1], k * PAGE, 64);
                let mut reqs = [(2usize, c.clone())];
                steps_vs_solo(&net, &mut p, &mut reqs, &[&ref_c], steps, &what);
                assert!(
                    pool_bytes(&net, &p, 2, c.len() - 1 + steps) == ref_c.2,
                    "{what}: C's KV"
                );
                for &pg in &shared {
                    net.unpin_page(&mut p, pg).unwrap();
                }
                net.release(&mut p, 2, 0).unwrap();
                let (pg, m) = (p.page_info().unwrap(), p.pm.as_ref().unwrap());
                assert_eq!((pg.free, m.warm()), (total, 0), "{what}: every page back");
                assert_eq!(net.page_state(&p, shared[0]), Some((0, false)), "{what}");
                p.pm.as_ref().unwrap().check();
            }
        }
    }

    /// Two writers of one prefix write the same bytes (the property sharing
    /// rests on; C3's engine is to check it at run time in debug builds): one
    /// prompt fed into two slots of a shuffled pool in different chunks,
    /// every whole page byte-identical to its twin; a page of another
    /// prompt differs (the comparison isn't vacuous). f16 and q8.
    #[test]
    fn duplicate_pages_byte_equal() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 512;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let what = format!("{} {kv:?}", m.arch);
                let a = ids(400, 41, net.vocab);
                let o = ids(400, 42, net.vocab);
                let mut p = net.pool_with(3, ctx, Some(24), Some(0xd0d0)).unwrap();
                feed_chunks(&net, &mut p, 0, &a, 0, 37);
                feed_chunks(&net, &mut p, 1, &a, 0, 129);
                feed_chunks(&net, &mut p, 2, &o, 0, 64);
                let (p0, p1, p2) = (p.slot_pages(0), p.slot_pages(1), p.slot_pages(2));
                for i in 0..a.len() / PAGE {
                    assert_ne!(p0[i], p1[i]);
                    assert!(
                        net.same_page_bytes(&p, p0[i], p1[i]).unwrap(),
                        "{what}: page {i}"
                    );
                }
                assert!(
                    !net.same_page_bytes(&p, p0[0], p2[0]).unwrap(),
                    "{what}: another prompt"
                );
            }
        }
    }

    /// `map_pages` / `pin_page` / `unpin_page` refuse what would break the
    /// allocator (nothing changes): a plain pool, a free page, a page twice,
    /// past the cap; pinning a page no slot holds or one pinned already;
    /// unpinning one that isn't.
    #[test]
    fn share_calls_refuse_bad_pages() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ctx = 256;
        let net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
        let mut plain = net.pool_with(2, ctx, None, None).unwrap();
        assert!(net.map_pages(&mut plain, 1, &[0]).is_err());
        assert!(net.pin_page(&mut plain, 0).is_err());
        assert!(plain.slot_pages(0).is_empty());
        let mut p = net.pool_with(3, ctx, Some(12), None).unwrap();
        net.feed_slot(&mut p, 0, &ids(200, 5, net.vocab), 0)
            .unwrap();
        let a = p.slot_pages(0);
        assert_eq!(a.len(), 4);
        let before = p.page_info().unwrap();
        let free_page = (0..12u32).find(|q| !a.contains(q)).unwrap();
        assert!(
            net.map_pages(&mut p, 1, &[free_page]).is_err(),
            "a free page"
        );
        assert!(
            net.map_pages(&mut p, 1, &[a[0], a[0]]).is_err(),
            "a page twice"
        );
        assert!(net.map_pages(&mut p, 0, &[a[0]]).is_err(), "its own page");
        assert!(
            net.map_pages(&mut p, 1, &[a[0], a[1], a[2], a[3], a[0]])
                .is_err(),
            "past the cap"
        );
        assert!(
            net.pin_page(&mut p, free_page).is_err(),
            "pin: no slot holds it"
        );
        assert!(net.unpin_page(&mut p, a[0]).is_err(), "unpin: not pinned");
        assert_eq!(p.page_info().unwrap(), before, "nothing changed");
        net.pin_page(&mut p, a[0]).unwrap();
        assert!(net.pin_page(&mut p, a[0]).is_err(), "pinned twice");
        net.map_pages(&mut p, 1, &a[..2]).unwrap();
        assert_eq!(p.slot_pages(1), a[..2]);
        p.pm.as_ref().unwrap().check();
    }

    /// Pool shapes no pool has (#288's second-family review, MUST 2):
    /// slots, positions, pages or table entries past what the device's
    /// u32 rows and i32 positions hold, by `pool_shape` alone (no GPU).
    const ABSURD: [(usize, usize, Option<usize>); 8] = [
        (usize::MAX, 1, Some(1)),
        (1 << 36, 1, Some(1)),
        (usize::MAX, usize::MAX, Some(1)),
        (2, POS_MAX + 1, Some(4)),
        (1, 1, Some(usize::MAX)),
        (1, 1, Some(u32::MAX as usize / PAGE)),
        (1 << 20, 1 << 20, Some(4)),
        (usize::MAX, 2, None),
    ];

    /// A caller's absurd sizes (#288's second-family review, MUSTs 1 and 2)
    /// are Errs before anything is allocated or written: never a panic
    /// (debug), a wrapped size (release) or an allocation that aborts.
    /// Pool shapes: `pool_shape`, the byte estimates (usize::MAX: more than
    /// any GPU), `pool_with`; a feed's start near usize::MAX; a row's
    /// position. The pool then takes valid calls, as a fresh one does.
    #[test]
    fn pool_refuses_absurd_sizes() {
        for (slots, ctx, pages) in ABSURD {
            let e = pool_shape(slots, ctx, pages);
            assert!(e.is_err(), "{slots} x {ctx}, pages {pages:?}: {e:?}");
        }
        assert_eq!(pool_shape(3, 256, Some(12)), Ok((13 * PAGE, 12)));
        assert_eq!(pool_shape(3, 256, None), Ok((768, 0)));
        assert_eq!(
            pool_shape(1, POS_MAX, Some(1)),
            Ok((2 * PAGE, POS_MAX.div_ceil(PAGE)))
        );
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ctx = 256;
        let net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
        let kv = CacheKv::F16;
        for (slots, c, pages) in ABSURD {
            let e = net.pool_with(slots, c, pages, None).err();
            let e = e.unwrap_or_else(|| panic!("{slots} x {c}, pages {pages:?}: a pool"));
            eprintln!("{slots} x {c}, pages {pages:?}: {e}");
            if let Some(n) = pages {
                assert_eq!(net.pool_paged_bytes(kv, slots, c, n), usize::MAX);
                assert_eq!(net.serve_paged_bytes(kv, slots, c, n), usize::MAX);
            }
        }
        // Shapes `pool_shape` takes that are still no pool: more slots than
        // a pass's rows; a slot's positions past the free VRAM's scratch.
        for (slots, c) in [(net.batch_for(ctx) + 1, ctx), (2, POS_MAX)] {
            let e = net.pool_with(slots, c, Some(4), None).err();
            let e = e.unwrap_or_else(|| panic!("{slots} x {c}: a pool"));
            eprintln!("{slots} x {c}, 4 pages: {e}");
        }
        assert_eq!(net.serve_bytes_kv(kv, 2, usize::MAX), usize::MAX);
        assert_eq!(net.serve_bytes_kv(kv, usize::MAX, 2), usize::MAX);
        // A start near usize::MAX, or a run past the slot: Err, nothing taken.
        let mut p = net.pool_with(3, ctx, Some(12), Some(0xbad)).unwrap();
        let before = p.page_info().unwrap();
        let t = ids(2, 9, net.vocab);
        for (start, n) in [
            (usize::MAX, 1),
            (usize::MAX - 1, 2),
            (usize::MAX, 2),
            (ctx, 1),
            (ctx - 1, 2),
        ] {
            let e = net.feed_slot(&mut p, 1, &t[..n], start);
            assert!(e.is_err(), "feed {n} tokens at {start}");
        }
        for pos in [usize::MAX, ctx] {
            let row = SeqRow {
                token: t[0],
                pos,
                slot: 1,
                head: RowHead::Argmax,
            };
            let e = net.step_rows(&mut p, &[row]);
            assert!(matches!(e, Err(StepError::Input(_))), "a row at {pos}");
        }
        assert_eq!(p.page_info().unwrap(), before, "nothing taken");
        assert!(p.slot_pages(1).is_empty());
        // Then a feed and a step, the bits of a fresh pool's.
        let prompt = ids(70, 3, net.vocab);
        let mut fresh = net.pool_with(3, ctx, Some(12), Some(0xbad)).unwrap();
        let mut got = Vec::new();
        for p in [&mut p, &mut fresh] {
            net.feed_slot(p, 1, &prompt[..69], 0).unwrap();
            let row = SeqRow {
                token: prompt[69],
                pos: 69,
                slot: 1,
                head: RowHead::Argmax,
            };
            let out = net.step_rows(p, &[row]).unwrap();
            got.push((out, pool_bytes(&net, p, 1, 70)));
        }
        assert!(got[0] == got[1], "after the refused calls");
    }

    /// The RAM tier's page copies (#166's `page_in` / `page_out_id`) under
    /// sharing's immutability rule: a page is written into a slot only
    /// while private (not into a page mapped from another slot, nor one the
    /// index pins), and copied out by id only while live (held, or warm),
    /// so C3's eviction copies a page out before `unpin_page` retires it.
    /// Debug builds panic on a break, before any copy is enqueued; release
    /// builds don't check (no behaviour change: nothing maps or pins yet).
    #[test]
    fn page_copies_respect_sharing() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ctx = 256;
        let net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
        let mut p = net.pool_with(3, ctx, Some(12), Some(0x51ab)).unwrap();
        net.feed_slot(&mut p, 0, &ids(200, 5, net.vocab), 0)
            .unwrap();
        let a = p.slot_pages(0);
        assert_eq!(a.len(), 4);
        let pb = net.pool_page_bytes(&p).expect("an image");
        let mut host = g.host_alloc(pb).unwrap();
        // Ok on a release build (unchecked), a panic on a debug one.
        let refused = |r: std::thread::Result<Result<(), String>>, what: &str| {
            let panicked = r.is_err();
            assert_eq!(
                panicked,
                cfg!(debug_assertions),
                "{what}: panicked {panicked} (debug builds must, release ones don't check)"
            );
            if let Ok(r) = r {
                r.unwrap();
            }
        };
        fn catch(
            f: impl FnOnce() -> Result<(), String>,
        ) -> std::thread::Result<Result<(), String>> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        }
        let free_page = (0..12u32).find(|q| !a.contains(q)).unwrap();
        refused(
            catch(|| net.pool_page_id_io(&p, free_page, &mut host, 0, false)),
            "out of a free page",
        );
        // a[0] pinned, a[0..2] mapped into slot 1: shared.
        net.pin_page(&mut p, a[0]).unwrap();
        net.map_pages(&mut p, 1, &a[..2]).unwrap();
        for (slot, page, what) in [
            (1, 0, "into a mapped, pinned page"),
            (1, 1, "into a mapped page"),
            (0, 1, "into a page another slot maps"),
        ] {
            refused(
                catch(|| net.pool_page_io(&p, slot, page, &mut host, 0, true)),
                what,
            );
        }
        refused(
            catch(|| net.pool_page_id_io(&p, a[0], &mut host, 0, true)),
            "into a pinned page by id",
        );
        // Private pages: written, and every page read out, as before.
        net.pool_page_io(&p, 0, 3, &mut host, 0, true).unwrap();
        net.pool_page_id_io(&p, a[3], &mut host, 0, true).unwrap();
        for (i, &pg) in a.iter().enumerate() {
            net.pool_page_io(&p, 0, i, &mut host, 0, false).unwrap();
            net.pool_page_id_io(&p, pg, &mut host, 0, false).unwrap();
        }
        // Both slots gone: a[0] is warm (pinned, no slot), still copied out
        // by id; unpinned, it retires and can't be.
        net.release(&mut p, 0, 0).unwrap();
        net.release(&mut p, 1, 0).unwrap();
        assert_eq!(p.pm.as_ref().unwrap().warm(), 1);
        net.pool_page_id_io(&p, a[0], &mut host, 0, false).unwrap();
        net.unpin_page(&mut p, a[0]).unwrap();
        refused(
            catch(|| net.pool_page_id_io(&p, a[0], &mut host, 0, false)),
            "out of an unpinned, retired page",
        );
        g.sync().unwrap();
        p.pm.as_ref().unwrap().check();
    }

    /// #289: `pool_page_io` of a page near usize::MAX is an Err that
    /// copies nothing, in every layout. Before its range check was checked,
    /// a plain pool's slot s >= 1 passed it in release builds with page
    /// usize::MAX or usize::MAX / PAGE (`(page + 1) * PAGE` wrapped to 0),
    /// and its base wrapped to slot s - 1's last page: a `page_in` wrote
    /// another slot's positions (a debug build panicked on the overflow).
    #[test]
    fn page_io_refuses_wrapped_pages() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let ctx = 256;
        let net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
        for lay in LAYS {
            let mut p = pool_of(&net, 3, ctx, lay);
            for s in 0..3 {
                net.feed_slot(&mut p, s, &ids(ctx, s as u32 + 1, net.vocab), 0)
                    .unwrap();
            }
            let bytes = |p: &CudaPool| -> Vec<Vec<u8>> {
                g.sync().unwrap();
                (0..3).map(|s| pool_bytes(&net, p, s, ctx)).collect()
            };
            let before = bytes(&p);
            let pb = net.pool_page_bytes(&p).expect("an image");
            let mut host = g.host_alloc(pb).unwrap();
            host.bytes_mut().unwrap().fill(0x5a);
            // The wrapping pages first (slots 1 and 2: their wrapped base
            // is in the pool), then slot 0's and plain out-of-range ones.
            let wrap = [usize::MAX, usize::MAX / PAGE];
            let groups = [
                [1, 2].map(|s| wrap.map(|pg| (s, pg))).concat(),
                [(0, wrap[0]), (0, wrap[1]), (1, ctx / PAGE), (3, 0)].to_vec(),
            ];
            for (n, group) in groups.iter().enumerate() {
                let mut took = Vec::new();
                for &(slot, page) in group {
                    for to_dev in [true, false] {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            net.pool_page_io(&p, slot, page, &mut host, 0, to_dev)
                        }));
                        if !matches!(r, Ok(Err(_))) {
                            let r = r.map_err(|_| "a panic");
                            took.push(format!("slot {slot} page {page} to_dev {to_dev}: {r:?}"));
                        }
                    }
                }
                let wrote = bytes(&p) != before;
                let read = host.bytes_mut().unwrap().iter().any(|&b| b != 0x5a);
                assert!(
                    took.is_empty() && !wrote && !read,
                    "{lay:?}, group {n}: not refused: {took:?}; a slot's positions written: \
                     {wrote}; the host buffer written: {read}"
                );
            }
        }
    }

    /// The host-to-device copies of a `Gpu` from `failing_htod` fail while
    /// this is set (`CUDA_ERROR_UNKNOWN`, nothing enqueued).
    static HTOD_FAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// #289's fault injection: `g`'s driver table becomes the real one with
    /// `cuMemcpyHtoDAsync_v2` failing while `HTOD_FAIL` is set (a page-table
    /// write is one: `DevBuf::write_at`).
    fn failing_htod(g: &mut crate::cuda::Gpu) {
        use crate::cuda::ffi::{CUdeviceptr, CUresult, CUstream, Driver};
        use std::ffi::c_void;
        use std::sync::OnceLock;
        static REAL: OnceLock<&'static Driver> = OnceLock::new();
        unsafe extern "C" fn htod(
            dst: CUdeviceptr,
            src: *const c_void,
            n: usize,
            s: CUstream,
        ) -> CUresult {
            if HTOD_FAIL.load(std::sync::atomic::Ordering::SeqCst) {
                return 999;
            }
            // SAFETY: the caller's arguments, to the real entry point.
            unsafe { (REAL.get().unwrap().cuMemcpyHtoDAsync_v2)(dst, src, n, s) }
        }
        let real: &'static Driver = REAL.get_or_init(|| g.d);
        // SAFETY: a table of fn pointers: plain bits, no drop.
        let mut fake: Driver = unsafe { std::ptr::read(real) };
        fake.cuMemcpyHtoDAsync_v2 = htod;
        g.d = Box::leak(Box::new(fake));
    }

    /// `table_write_failure_leaves_the_pool`'s op on slot pool `p` whose
    /// slot 0 holds 200 positions (`a` its pages).
    fn table_op<'g>(
        net: &CudaQwen2<'g>,
        p: &mut CudaPool<'g>,
        op: &str,
        a: &[u32],
    ) -> Result<(), String> {
        match op {
            "reserve" => net
                .reserve(p, 1, 130)
                .map(|short| assert_eq!(short, 0, "pages short")),
            "map_pages" => net.map_pages(p, 2, &a[..2]),
            _ => net.release(p, 0, 64),
        }
    }

    /// #289: a page-table write that fails (injected: `failing_htod`, the
    /// copy refused, nothing enqueued) in `reserve`, `map_pages` or
    /// `release` is an Err that leaves the pool as it was: every slot's
    /// pages, each page's refs and pin, the free count, the device table.
    /// The op then done for real, the pool goes on with the bits and the
    /// very pages (the allocator's free list, and shuffled its seed, as
    /// they were too) of a pool that never failed. LIFO pages (serving's
    /// layout) and shuffled ones. Before, each op changed the host map
    /// first, then wrote the table. (A copy enqueued whose sync fails isn't
    /// injected: `reserve`'s doc.)
    #[test]
    fn table_write_failure_leaves_the_pool() {
        use std::sync::atomic::Ordering::SeqCst;
        let Some(mut g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        failing_htod(&mut g);
        let km = Kernels::module(&g).unwrap();
        let ctx = 256;
        let net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
        let (a_ids, b_ids) = (ids(200, 5, net.vocab), ids(131, 7, net.vocab));
        type State = (
            Vec<Vec<u32>>,
            crate::lm::PoolPages,
            Vec<Option<(u32, bool)>>,
            Vec<u32>,
        );
        let state = |p: &CudaPool| -> State {
            let info = p.page_info().unwrap();
            (
                (0..3).map(|s| p.slot_pages(s)).collect(),
                info.clone(),
                (0..info.total as u32).map(|pg| p.page_state(pg)).collect(),
                p.c.tab.as_ref().unwrap().read().unwrap(),
            )
        };
        let mut changed = Vec::new();
        for (lay, op) in [None, Some(0x289)]
            .into_iter()
            .flat_map(|sh| ["reserve", "map_pages", "release"].map(|op| (sh, op)))
        {
            let op_at = format!("{} {op}", if lay.is_some() { "shuffled" } else { "lifo" });
            let mut pools = [0, 1].map(|_| net.pool_with(3, ctx, Some(12), lay).unwrap());
            for p in &mut pools {
                net.feed_slot(p, 0, &a_ids, 0).unwrap();
            }
            let a = pools[0].slot_pages(0);
            assert_eq!(a.len(), 4);
            let [p, fresh] = &mut pools;
            let before = state(p);
            HTOD_FAIL.store(true, SeqCst);
            let r = table_op(&net, p, op, &a);
            HTOD_FAIL.store(false, SeqCst);
            assert!(r.is_err(), "{op_at}: the failed table write is an Err");
            if state(p) != before {
                eprintln!("{op_at}: the pool changed after a failed table write");
                changed.push(op_at);
                continue;
            }
            // Done for real, then a feed and a step: as a pool that never failed.
            let mut got = Vec::new();
            for p in [p, fresh] {
                table_op(&net, p, op, &a).unwrap();
                net.feed_slot(p, 1, &b_ids[..130], 0).unwrap();
                let row = SeqRow {
                    token: b_ids[130],
                    pos: 130,
                    slot: 1,
                    head: RowHead::Argmax,
                };
                let out = net.step_rows(p, &[row]).unwrap();
                got.push((out, pool_bytes(&net, p, 1, 131), state(p)));
            }
            assert!(got[0] == got[1], "{op_at}: after the failed write");
        }
        assert!(
            changed.is_empty(),
            "a failed table write changed the pool: {changed:?}"
        );
    }

    /// kvsave over pages (spec §3.1.5): a paged slot's image is a plain
    /// cache's (the file format doesn't change); it restores into a plain
    /// cache and into a slot of a differently shuffled pool, and both
    /// continue as the slot does.
    #[test]
    fn paged_kvsave_round_trip() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 320;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let what = format!("{} {kv:?}", m.arch);
                let prompt = ids(151, 21, net.vocab);
                let n = 150;
                let mut plain = net.new_cache(ctx);
                net.feed_batch(&prompt[..n], 0, &mut plain);
                let mut want_img = Vec::new();
                net.save_kv(&plain, 0, n, &mut want_img).unwrap();
                let pa = |seed| net.pool_with(3, ctx, Some(16), Some(seed)).unwrap();
                let mut p = pa(1);
                net.feed_slot(&mut p, 2, &ids(70, 3, net.vocab), 0).unwrap();
                net.feed_slot(&mut p, 1, &prompt[..n], 0).unwrap();
                let v = net.slot_view(&p, 1).unwrap();
                let mut img = Vec::new();
                net.save_kv(&v, 0, n, &mut img).unwrap();
                assert!(img == want_img, "{what}: image");
                assert!(net.save_kv(&v, 0, 193, &mut Vec::new()).is_err(), "{what}");
                let want = cont(&net, &mut plain, prompt[n], n);
                let mut c2 = net.new_cache(ctx);
                net.load_kv(&mut c2, 0, n, &mut &img[..]).unwrap();
                assert_eq!(
                    cont(&net, &mut c2, prompt[n], n),
                    want,
                    "{what}: restored into a plain cache"
                );
                let mut q = pa(2);
                net.feed_slot(&mut q, 0, &ids(130, 4, net.vocab), 0)
                    .unwrap();
                assert_eq!(net.reserve(&mut q, 2, n + 8), Ok(0));
                let mut w = net.slot_view(&q, 2).unwrap();
                net.load_kv(&mut w, 0, n, &mut &img[..]).unwrap();
                assert_eq!(
                    cont(&net, &mut w, prompt[n], n),
                    want,
                    "{what}: restored into another pool"
                );
                let mut v = v;
                assert_eq!(net.reserve(&mut p, 1, n + 8), Ok(0));
                assert_eq!(
                    cont(&net, &mut v, prompt[n], n),
                    want,
                    "{what}: the slot itself"
                );
            }
        }
    }

    /// serve's single-request cache over a paged pool (`slot_view_bare`):
    /// no batch scratch of its own; with the pool's lent it runs the
    /// one-sequence calls (prefill, decode graphs, a verify with rejected
    /// guesses, a prefix refed) with a plain cache's picks and KV bytes;
    /// the pool refuses its own passes while it is lent, and after
    /// `return_scratch` its steps run as before (the same bits as alone).
    /// f16 and q8, qwen2 and qwen3.
    #[test]
    fn bare_view_borrows_the_pool_scratch() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        for m in models() {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 192;
                let net = CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false).unwrap();
                let what = format!("{} {kv:?}", m.arch);
                // 91 tokens: `run` uses the first 90, the pool's step after the loan
                // the 91st (at position 90). ids' first 90 are `run`'s prompt.
                let prompt = ids(91, 77, net.vocab);
                let mut plain = net.new_cache(ctx);
                let want = run(&net, &prompt, &mut plain);
                let want_kv = slot_bytes(&net, &plain, 0, 90);
                let mut p = pool_of(&net, 3, ctx, Lay::Shuffled(9));
                let mut v = net.slot_view_bare(&p, 1).unwrap();
                assert!(v.b.is_none(), "{what}: a bare view");
                assert_eq!(net.reserve(&mut p, 1, ctx), Ok(0));
                net.lend_scratch(&mut p, &mut v).unwrap();
                assert!(
                    net.feed_slot(&mut p, 0, &prompt[..5], 0).is_err(),
                    "{what}: lent"
                );
                assert_eq!(run(&net, &prompt, &mut v), want, "{what}: picks");
                assert!(pool_bytes(&net, &p, 1, 90) == want_kv, "{what}: KV bytes");
                net.return_scratch(&mut p, &mut v).unwrap();
                assert!(
                    v.b.is_none() && p.c.b.as_ref().unwrap().logits_rows,
                    "{what}"
                );
                // The pool's own step after the loan: slot 1 goes on from 90.
                let (refs, _, _) = solo(&net, ctx, &prompt[..91], Kind::Greedy, 1);
                let row = SeqRow {
                    token: prompt[90],
                    pos: 90,
                    slot: 1,
                    head: RowHead::Argmax,
                };
                // Positions 40..90 were refed by `run`: the rows are prompt's.
                assert_eq!(net.step_rows(&mut p, &[row]).unwrap(), refs, "{what}: step");
                // A plain pool's view has its own scratch: lending is a no-op.
                let mut q = pool_of(&net, 2, ctx, Lay::Plain);
                let mut w = net.slot_view_bare(&q, 0).unwrap();
                assert!(w.b.is_some(), "{what}");
                net.lend_scratch(&mut q, &mut w).unwrap();
                assert!(q.c.b.is_some(), "{what}");
            }
        }
    }

    /// `oom_setup`'s: the pool, the prompts, their solo results (`solo`),
    /// the bare view, its prompt and the picks `run` gives on a plain cache.
    type OomSetup<'g> = (
        CudaPool<'g>,
        Vec<Vec<u32>>,
        Vec<(Vec<RowOut>, Vec<u32>, Vec<u8>)>,
        CudaCache<'g>,
        Vec<u32>,
        Vec<u32>,
    );

    /// The `graph_oom_*` tests' setup: a 0.5B with graphs, three requests
    /// fed into a shuffled paged pool, their solo results for `steps`, and a
    /// bare view (reserved) with the picks `run` gives on a plain cache.
    /// Each kernel is launched once first (kernel by kernel), so nothing
    /// is left to load when VRAM is short.
    fn oom_setup<'g>(net: &mut CudaQwen2<'g>, steps: usize) -> OomSetup<'g> {
        let ctx = 192;
        let v = net.vocab;
        let prompts: Vec<Vec<u32>> = (0..3).map(|i| ids(40 + 9 * i, 300 + i as u32, v)).collect();
        let refs: Vec<_> = prompts
            .iter()
            .map(|p| solo(net, ctx, p, Kind::Greedy, steps))
            .collect();
        let solo_view = ids(90, 33, v); // `run` takes 90
        let mut plain = net.new_cache(ctx);
        let want_view = run(net, &solo_view, &mut plain);
        net.graphs = false;
        {
            let mut w = pool_of(net, 4, ctx, Lay::Paged);
            for (i, pr) in prompts.iter().enumerate() {
                net.feed_slot(&mut w, i, &pr[..10], 0).unwrap();
            }
            let rows: Vec<SeqRow> = (0..3)
                .map(|i| SeqRow {
                    token: 5,
                    pos: 10,
                    slot: i,
                    head: RowHead::Argmax,
                })
                .collect();
            net.step_rows(&mut w, &rows).unwrap();
        }
        net.graphs = true;
        let mut p = pool_of(net, 4, ctx, Lay::Shuffled(5));
        for (i, pr) in prompts.iter().enumerate() {
            net.feed_slot(&mut p, i, &pr[..pr.len() - 1], 0).unwrap();
        }
        let view = net.slot_view_bare(&p, 3).unwrap();
        assert_eq!(net.reserve(&mut p, 3, ctx), Ok(0));
        (p, prompts, refs, view, solo_view, want_view)
    }

    /// One greedy step of the three requests in `hist` (slots 0..3), checked
    /// against their solo results at step `step`.
    fn oom_step<'g>(
        net: &CudaQwen2<'g>,
        p: &mut CudaPool<'g>,
        hist: &mut [Vec<u32>],
        refs: &[(Vec<RowOut>, Vec<u32>, Vec<u8>)],
        step: usize,
    ) {
        let rows: Vec<SeqRow> = (0..3)
            .map(|i| SeqRow {
                token: hist[i][hist[i].len() - 1],
                pos: hist[i].len() - 1,
                slot: i,
                head: RowHead::Argmax,
            })
            .collect();
        let outs = net.step_rows(p, &rows).unwrap();
        for (i, o) in outs.into_iter().enumerate() {
            assert_eq!(o, refs[i].0[step], "request {i} step {step}");
            let RowOut::Pick(t) = o else { unreachable!() };
            hist[i].push(t);
        }
    }

    /// Resets the injected graph failures (`inject_graph_oom`) when dropped.
    struct NoInject;
    impl Drop for NoInject {
        fn drop(&mut self) {
            crate::cuda::inject_graph_oom(0);
        }
    }

    /// Out of VRAM for a step's graph (the bella crash, 1018-233201-7bb1:
    /// cuGraphInstantiateWithFlags out of memory, fatal to the engine),
    /// injected (no real memory pressure: it runs on any host): one failed
    /// instantiation is retried (the graph made), and when they keep
    /// failing pool steps and a bare view's decode run kernel by kernel: the
    /// same results and KV bytes as alone, the fallback counted.
    #[test]
    fn graph_oom_falls_back_to_kernels() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        let mut net = CudaQwen2::with_kv(&g, &km, &m, 192, CacheKv::F16, false).unwrap();
        if !net.graphs {
            return; // AXON_CUDA_GRAPHS=0: no graphs to fail
        }
        let (mut p, prompts, refs, mut view, solo_view, want_view) = oom_setup(&mut net, 4);
        let _reset = NoInject;
        let mut hist = prompts.clone();
        // One failure: the retry makes the graph.
        crate::cuda::inject_graph_oom(1);
        oom_step(&net, &mut p, &mut hist, &refs, 0);
        // Every instantiation fails: kernel by kernel.
        let (_, eager0) = crate::cuda::qwen2::graph_oom_counts();
        crate::cuda::inject_graph_oom(1 << 20);
        p.graphs.clear();
        for step in 1..4 {
            oom_step(&net, &mut p, &mut hist, &refs, step);
        }
        for i in 0..3 {
            assert!(
                pool_bytes(&net, &p, i, hist[i].len() - 1) == refs[i].2,
                "request {i}: KV"
            );
        }
        net.lend_scratch(&mut p, &mut view).unwrap();
        assert_eq!(
            run(&net, &solo_view, &mut view),
            want_view,
            "the view's picks"
        );
        net.return_scratch(&mut p, &mut view).unwrap();
        let (_, eager1) = crate::cuda::qwen2::graph_oom_counts();
        assert!(eager1 > eager0, "no step fell back to kernels");
    }

    /// MEASURE (not a check of the fallback: `graph_oom_falls_back_to_kernels`
    /// is, by injection): step graphs made under real memory pressure. VRAM
    /// is taken a chunk at a time after the pool is made (a chunk that
    /// doesn't fit halved down to 64 KiB), a step after each with every graph
    /// made anew, the free memory printed each step, and whether any graph
    /// failed (then that step ran kernel by kernel). Every step's results ==
    /// running alone either way. MEASURED on avante (sm_89, the 0.5B,
    /// 1019-121102-7106): free memory reached 2.56 MiB at step 25 and stayed
    /// there while small allocations kept succeeding (sub-allocated inside
    /// mapped 2 MiB granules), and every graph through step 96 instantiated:
    /// a fill can't make one fail there. AXON_TEST_FILL_VRAM=1 only, never on
    /// a GPU driving a desktop (it starves the display).
    #[test]
    #[ignore]
    fn graph_oom_fill_vram() {
        if std::env::var("AXON_TEST_FILL_VRAM").as_deref() != Ok("1") {
            eprintln!("graph_oom_fill_vram: AXON_TEST_FILL_VRAM=1 to run (never on a desktop GPU)");
            return;
        }
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::model() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        let mut net = CudaQwen2::with_kv(&g, &km, &m, 192, CacheKv::F16, false).unwrap();
        if !net.graphs || !km.mma() {
            return;
        }
        let steps = 96; // ~30 to drain (a quarter of what is free each), then the halvings
        let (mut p, prompts, refs, _view, _, _) = oom_setup(&mut net, steps);
        let (_, eager0) = crate::cuda::qwen2::graph_oom_counts();
        let mut hist = prompts.clone();
        let mut held = Vec::new();
        let mut step = 0;
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let free = || g.info().unwrap().free_bytes;
        // A step after each allocation, every graph made anew (cleared), until
        // one can't be instantiated. The driver hands out 2 MiB granules: once
        // a chunk doesn't fit, smaller ones are tried (down to 64 KiB) before
        // the memory counts as gone.
        let mut chunk = (free() as usize / 4).max(64 << 10);
        let mut failed_at = None;
        while step < steps {
            p.graphs.clear();
            let before = free();
            oom_step(&net, &mut p, &mut hist, &refs, step);
            step += 1;
            if crate::cuda::qwen2::graph_oom_counts().1 > eager0 {
                failed_at = Some(before);
                eprintln!(
                    "step {step}: the graph failed with {:.2} MiB free",
                    mib(before)
                );
                break;
            }
            chunk = chunk.min((free() as usize / 4).max(64 << 10));
            loop {
                match g.alloc(chunk) {
                    Ok(b) => {
                        held.push(b);
                        break;
                    }
                    Err(_) if chunk > 64 << 10 => chunk /= 2,
                    Err(_) => break,
                }
            }
            eprintln!(
                "step {step}: graph made; {:.2} MiB free after taking {} KiB",
                mib(free()),
                chunk >> 10
            );
        }
        // The rest of a few steps, still under the pressure, each graph made
        // anew: kernel by kernel while instantiation keeps failing.
        let end = (step + 4).min(steps);
        while step < end {
            p.graphs.clear();
            oom_step(&net, &mut p, &mut hist, &refs, step);
            step += 1;
        }
        drop(held);
        let (_, eager1) = crate::cuda::qwen2::graph_oom_counts();
        match failed_at {
            Some(f) => eprintln!(
                "graph_oom_fill_vram: the first graph failed with {:.2} MiB free; {} steps kernel by kernel",
                mib(f),
                eager1 - eager0
            ),
            None => eprintln!(
                "graph_oom_fill_vram: every graph instantiated, down to {:.2} MiB free",
                mib(free())
            ),
        }
    }

    /// MEASURE (not a check): VRAM one captured step graph takes, by key,
    /// on `AXON_STEP_MODEL` (default the 0.5B): free memory before and after
    /// the step that captures it (cuMemGetInfo), a pool of 16 slots of
    /// 4096; and a slot view's decode graph. `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn pool_graph_bytes() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let m = match std::env::var("AXON_STEP_MODEL") {
            Ok(p) => crate::gguf::load_with(&p, Some(false)).unwrap(),
            Err(_) => match crate::testutil::model() {
                Some(m) => m,
                None => return,
            },
        };
        g.sync().unwrap();
        let (t0, f0) = (
            std::time::Instant::now(),
            g.info().unwrap().free_bytes as i64,
        );
        let km = Kernels::module(&g).unwrap();
        let f1 = g.info().unwrap().free_bytes as i64;
        eprintln!(
            "kernel module load: {:.2} MiB, {:.1} ms",
            (f0 - f1) as f64 / (1 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        let ctx = 4096;
        let mut net = CudaQwen2::new(&g, &km, &m, ctx).unwrap();
        eprintln!(
            "model: {} ({} layers, dim {}; AXON_STEP_MODEL {:?})",
            m.arch,
            net.layers.len(),
            net.dim,
            std::env::var("AXON_STEP_MODEL").ok()
        );
        let v = net.vocab;
        let mut p = net.pool_with(16, ctx, Some(16 * 8), None).unwrap();
        let prompt = ids(300, 7, v);
        for s in 0..16 {
            net.feed_slot(&mut p, s, &prompt, 0).unwrap();
        }
        let free = || g.info().unwrap().free_bytes as i64;
        let mib = |b: i64| b as f64 / (1 << 20) as f64;
        let spec = CandSpec {
            k: 40,
            penalty: 1.1,
            last_n: 64,
        };
        let keys = [
            (1, 1),
            (2, 2),
            (4, 4),
            (8, 8),
            (16, 16),
            (1, 0),
            (8, 4),
            (16, 8),
        ];
        let mut total = 0;
        // Every key once kernel by kernel first (lazily loaded modules take
        // memory on a kernel's first launch), then with graphs: the delta is
        // the graph's.
        for with_graphs in [false, true] {
            net.graphs = with_graphs;
            // (rows, greedy rows, device-sampled rows): the step's graph key.
            for (nb, ng) in keys {
                let recent = prompt.clone();
                let rows: Vec<SeqRow> = (0..nb)
                    .map(|s| SeqRow {
                        token: prompt[299],
                        pos: 300,
                        slot: s,
                        head: if s < ng {
                            RowHead::Argmax
                        } else {
                            RowHead::Sample {
                                spec,
                                recent: &recent[..],
                                mask: None,
                            }
                        },
                    })
                    .collect();
                g.sync().unwrap();
                let f0 = free();
                net.step_rows(&mut p, &rows).unwrap();
                g.sync().unwrap();
                let d = f0 - free();
                if with_graphs {
                    total += d;
                    eprintln!("{}: step graph nb {nb} ng {ng}: {:.2} MiB", m.arch, mib(d));
                } else {
                    // Kernels launched the first time (lazily loaded modules
                    // would take memory here).
                    eprintln!(
                        "{}: first step nb {nb} ng {ng}, kernel by kernel: {:.2} MiB",
                        m.arch,
                        mib(d)
                    );
                }
            }
        }
        eprintln!("{}: 8 step graphs: {:.2} MiB", m.arch, mib(total));
        // The view's decode kernels loaded first, then its graph.
        let mut w = net.slot_view_bare(&p, 1).unwrap();
        net.lend_scratch(&mut p, &mut w).unwrap();
        net.graphs = false;
        g.sync().unwrap();
        let f0 = free();
        net.forward_argmax(prompt[299], 300, &mut w);
        g.sync().unwrap();
        eprintln!(
            "{}: first decode step, kernel by kernel: {:.2} MiB",
            m.arch,
            mib(f0 - free())
        );
        net.graphs = true;
        net.return_scratch(&mut p, &mut w).unwrap();
        let mut view = net.slot_view_bare(&p, 0).unwrap();
        net.lend_scratch(&mut p, &mut view).unwrap();
        g.sync().unwrap();
        let f0 = free();
        net.forward_argmax(prompt[299], 300, &mut view);
        g.sync().unwrap();
        eprintln!("{}: view decode graph: {:.2} MiB", m.arch, mib(f0 - free()));
        net.return_scratch(&mut p, &mut view).unwrap();
    }

    /// A wide pool on a 128-wide-head model (qwen3 0.6B; Llama 3.2 1B
    /// too, hd 64): 40 slots of 1152 positions, prompts up to 1100 tokens,
    /// 40 rows per step (at least ATT_NB_MIN, and 40 x 8 kv heads cover
    /// every GPU's SMs, so the attention is attn_blk_nb's; more than
    /// HEAD_SUB, so the head's slices split
    /// the greedy and the sampled rows, one selected on the host), on the
    /// f16 cache and the q8 one (groups of 32): every request's results and
    /// tokens == running it alone, and the slots' KV bytes == the solo
    /// caches'.
    #[test]
    fn pool_wide_long_steps_match_solo() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        let ms: Vec<Model> = [
            crate::testutil::qwen3_model(),
            crate::testutil::llama_model(),
        ]
        .into_iter()
        .flatten()
        .collect();
        let (slots, ctx, steps) = (40usize, 1152usize, 3usize);
        assert!(slots >= super::super::batch::ATT_NB_MIN);
        for (m, mode) in ms
            .iter()
            .flat_map(|m| [(m, CacheKv::F16), (m, CacheKv::Q8 { group: 32 })])
        {
            let net = CudaQwen2::with_kv(&g, &km, m, ctx, mode, false).unwrap();
            let v = net.vocab;
            assert!(slots > HEAD_SUB);
            let kinds: Vec<Kind> = (0..slots)
                .map(|i| match i % 4 {
                    0 | 2 => Kind::Greedy,
                    1 => Kind::Sampled(40, 1.1, i as u64),
                    _ if i == 3 => Kind::Sampled(0, 1.0, 99),
                    _ => Kind::Sampled(7, 1.3, i as u64),
                })
                .collect();
            let lens: Vec<usize> = (0..slots).map(|i| 1100 - (i * 53) % 1090).collect();
            let prompts: Vec<Vec<u32>> = (0..slots)
                .map(|i| ids(lens[i], 7000 + i as u32, v))
                .collect();
            let refs: Vec<_> = (0..slots)
                .map(|i| solo(&net, ctx, &prompts[i], kinds[i], steps))
                .collect();
            // The case needs >= ATT_NB_MIN slots of `ctx`: a (model, cache)
            // case whose pool the card can't hold (a 6 GB one: Qwen3-0.6B f16
            // needs 5.07 GiB for 40 x 1152, avante job 1027-090606-5804) is
            // skipped, said on stderr (seen with --nocapture only); the other
            // cases still run. It can't shrink the case.
            let mut p = match net.pool(slots, ctx) {
                Ok(p) => p,
                Err(e) if e.contains("of GPU memory") => {
                    eprintln!(
                        "skipping pool_wide_long_steps_match_solo case {} {mode:?} on this GPU: {e}",
                        m.arch
                    );
                    continue;
                }
                Err(e) => panic!("{e}"),
            };
            // Slot of request i: reversed.
            let slot_of = |i: usize| slots - 1 - i;
            for (i, pr) in prompts.iter().enumerate() {
                net.feed_slot(&mut p, slot_of(i), &pr[..pr.len() - 1], 0)
                    .unwrap();
            }
            let mut hist = prompts.clone();
            let mut sms: Vec<Option<Sampler>> = kinds
                .iter()
                .map(|k| match *k {
                    Kind::Greedy => None,
                    Kind::Sampled(k, pen, seed) => Some(sampler(k, pen, seed)),
                })
                .collect();
            for step in 0..steps {
                let specs: Vec<Option<CandSpec>> = sms
                    .iter()
                    .map(|s| s.as_ref().map(|s| s.cfg.spec()))
                    .collect();
                let rows: Vec<SeqRow> = (0..slots)
                    .map(|i| {
                        let h = &hist[i];
                        SeqRow {
                            token: h[h.len() - 1],
                            pos: h.len() - 1,
                            slot: slot_of(i),
                            head: match &specs[i] {
                                None => RowHead::Argmax,
                                Some(spec) => RowHead::Sample {
                                    spec: *spec,
                                    recent: &h[h.len() - spec.last_n.clamp(1, h.len())..],
                                    mask: None,
                                },
                            },
                        }
                    })
                    .collect();
                let outs = net.step_rows(&mut p, &rows).unwrap();
                for (i, o) in outs.into_iter().enumerate() {
                    let what = format!(
                        "{} {mode:?} request {i} (len {}) step {step}",
                        m.arch, lens[i]
                    );
                    assert_eq!(o, refs[i].0[step], "{what}");
                    let next = match (&o, sms[i].as_mut()) {
                        (RowOut::Pick(t), None) => *t,
                        (RowOut::Cands(cs), Some(s)) => s.pick(cs),
                        _ => panic!("{what}: a result of another head"),
                    };
                    hist[i].push(next);
                }
            }
            for i in 0..slots {
                assert_eq!(
                    hist[i], refs[i].1,
                    "{} {mode:?} request {i}: tokens",
                    m.arch
                );
                let n = hist[i].len() - 1;
                assert!(
                    pool_bytes(&net, &p, slot_of(i), n) == refs[i].2,
                    "{} {mode:?} request {i}: KV bytes",
                    m.arch
                );
            }
            // With --nocapture a gate can count the cases run and skipped.
            eprintln!(
                "pool_wide_long_steps_match_solo case {} {mode:?}: ran, {slots} x {ctx}",
                m.arch
            );
        }
    }

    /// Pool steps of 9..64 rows (9..16: q|k|v and gate|up in one gemvmx
    /// launch each, `bgemm_x`; past gemvm16: the products split between
    /// gemvm32 and gemm2's partial tiles, `takes_gemvm`; the head in one
    /// product over all rows; samp_tail in launches of HEAD_SUB rows), on
    /// the 0.5B and Llama 1B, mixed greedy and sampled rows: every
    /// request's results and tokens == running it alone, under each
    /// gemvm routing (AXON_GEMVM_MAX 16, 32, by shape); by shape up to 128
    /// rows (WP-A4).
    #[test]
    fn pool_steps_past_gemvm16_match_solo() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        let ms: Vec<Model> = [crate::testutil::model(), crate::testutil::llama_model()]
            .into_iter()
            .flatten()
            .collect();
        let (slots, ctx, steps) = (128usize, 256usize, 2usize);
        for m in ms {
            let mut net = CudaQwen2::with_kv(&g, &km, &m, ctx, CacheKv::F16, false).unwrap();
            let v = net.vocab;
            let kinds: Vec<Kind> = (0..slots)
                .map(|i| match i % 3 {
                    0 => Kind::Greedy,
                    1 => Kind::Sampled(40, 1.1, i as u64),
                    _ => Kind::Sampled(5, 1.0, i as u64),
                })
                .collect();
            let lens: Vec<usize> = (0..slots).map(|i| 20 + (i * 37) % 200).collect();
            let prompts: Vec<Vec<u32>> = (0..slots)
                .map(|i| ids(lens[i], 9000 + i as u32, v))
                .collect();
            let refs: Vec<_> = (0..slots)
                .map(|i| solo(&net, ctx, &prompts[i], kinds[i], steps))
                .collect();
            for vm in [16usize, 32, 0] {
                net.bf.vm_max = vm;
                // nb 9..16: q|k|v and gate|up on gemvmx (the gemvm limit
                // doesn't apply there, so once).
                let nbs: &[usize] = match vm {
                    0 => &[9, 12, 16, 17, 32, 33, 48, 64, 65, 96, 128],
                    _ => &[17, 33, 48, 64],
                };
                for &nb in nbs {
                    let mut p = net.pool(slots, ctx).unwrap();
                    for (i, pr) in prompts.iter().enumerate().take(nb) {
                        net.feed_slot(&mut p, i, &pr[..pr.len() - 1], 0).unwrap();
                    }
                    let mut hist: Vec<Vec<u32>> = prompts[..nb].to_vec();
                    let mut sms: Vec<Option<Sampler>> = kinds[..nb]
                        .iter()
                        .map(|k| match *k {
                            Kind::Greedy => None,
                            Kind::Sampled(k, pen, seed) => Some(sampler(k, pen, seed)),
                        })
                        .collect();
                    for step in 0..steps {
                        let specs: Vec<Option<CandSpec>> = sms
                            .iter()
                            .map(|s| s.as_ref().map(|s| s.cfg.spec()))
                            .collect();
                        let rows: Vec<SeqRow> = (0..nb)
                            .map(|i| {
                                let h = &hist[i];
                                SeqRow {
                                    token: h[h.len() - 1],
                                    pos: h.len() - 1,
                                    slot: i,
                                    head: match &specs[i] {
                                        None => RowHead::Argmax,
                                        Some(spec) => RowHead::Sample {
                                            spec: *spec,
                                            recent: &h[h.len() - spec.last_n.clamp(1, h.len())..],
                                            mask: None,
                                        },
                                    },
                                }
                            })
                            .collect();
                        let outs = net.step_rows(&mut p, &rows).unwrap();
                        for (i, o) in outs.into_iter().enumerate() {
                            let what =
                                format!("{} vm {vm} nb {nb} request {i} step {step}", m.arch);
                            assert_eq!(o, refs[i].0[step], "{what}");
                            let next = match (&o, sms[i].as_mut()) {
                                (RowOut::Pick(t), None) => *t,
                                (RowOut::Cands(cs), Some(s)) => s.pick(cs),
                                _ => panic!("{what}: a result of another head"),
                            };
                            hist[i].push(next);
                        }
                    }
                    for i in 0..nb {
                        assert_eq!(hist[i], refs[i].1, "{} vm {vm} nb {nb} request {i}", m.arch);
                    }
                }
            }
        }
    }

    /// Step cost of a pool vs the decode step, the C curve (MEASURE, not a
    /// check; `--ignored --nocapture` to see). `AXON_STEP_MODEL=path`
    /// (default the 0.5B); `AXON_STEP_DEPTHS` (default "600,4096"),
    /// `AXON_STEP_NB` (default "1,2,4,8,16,24,32,48,64"), `AXON_STEP_PROF`
    /// (the nb's profiled per kernel, default "1,8,16,32,64"; "" none),
    /// `AXON_STEP_VM` (gemvm's batch limits `BatchFns::vm_max` to compare,
    /// default the build's).
    /// Per depth: one pool of max(nb) slots (fewer if it doesn't fit), every
    /// slot fed `depth` tokens; then nb rows of distinct slots at position
    /// `depth`, greedy, graphs on (as serve), ms per step = median of 5 runs
    /// of 40 steps, against the decode step (forward_argmax) at that depth.
    /// The profile: one pass without graphs, an event after each `on`
    /// segment, summed per name over the layers (3rd of 3 rounds).
    #[test]
    #[ignore]
    fn pool_step_cost() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        // AXON_STEP_MODEL: one model file or several, comma-separated (one
        // job for a whole round).
        let paths: Vec<Option<String>> = match std::env::var("AXON_STEP_MODEL") {
            Ok(v) => v.split(',').map(|p| Some(p.trim().to_string())).collect(),
            Err(_) => vec![None],
        };
        for path in paths {
            let m = match &path {
                Some(p) => crate::gguf::load_with(p, Some(false)).unwrap(),
                None => match crate::testutil::model() {
                    Some(m) => m,
                    None => return,
                },
            };
            let list = |var: &str, def: &str| -> Vec<usize> {
                std::env::var(var)
                    .unwrap_or(def.into())
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim().parse().unwrap())
                    .collect()
            };
            let depths = list("AXON_STEP_DEPTHS", "600,4096");
            let nbs = list("AXON_STEP_NB", "1,2,4,8,16,24,32,48,64");
            let profs = list("AXON_STEP_PROF", "1,8,16,32,64");
            // gemvm's batch limits to compare (the last one profiled), default
            // the build's.
            let vms = match list("AXON_STEP_VM", "") {
                v if v.is_empty() => vec![0],
                v => v,
            };
            // AXON_STEP_X: bgemm_x on (1) / off (0), in turn (default 1).
            let xs = list("AXON_STEP_X", "1");
            // AXON_STEP_KM: the kernel builds to run in turn per depth, e.g.
            // "plain,SOME_DEFINE,plain,SOME_DEFINE" (prefill.cu experiments).
            let kms: Vec<String> = std::env::var("AXON_STEP_KM")
                .unwrap_or("plain".into())
                .split(',')
                .map(|s| s.trim().to_string())
                .collect();
            // Each entry "plain", or defines joined by '+' (e.g. "AXON_G2_ZFILL+FOO=1").
            let mods: Vec<(String, crate::cuda::Module)> = kms
                .iter()
                .map(|k| {
                    let mut opts = vec!["--std=c++17".to_string(), "--ftz=false".to_string()];
                    if k != "plain" {
                        opts.extend(k.split('+').map(|d| format!("-D{d}")));
                    }
                    let o: Vec<&str> = opts.iter().map(|s| s.as_str()).collect();
                    let m = crate::cuda::Module::load(&g, crate::cuda::KERNELS, &o)
                        .unwrap()
                        .0;
                    (k.clone(), m)
                })
                .collect();
            let time = |f: &mut dyn FnMut()| {
                f();
                let mut v: Vec<f64> = (0..5)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        for _ in 0..40 {
                            f();
                        }
                        t.elapsed().as_secs_f64() * 1e3 / 40.0
                    })
                    .collect();
                v.sort_by(f64::total_cmp);
                v[2]
            };
            let name = path.as_deref().unwrap_or("default 0.5B");
            let gi = g.info().unwrap();
            eprintln!("C curve: {name} ({}), {} ({} SMs)", m.arch, gi.name, gi.sms);
            for (&depth, kname) in depths.iter().flat_map(|d| kms.iter().map(move |k| (d, k))) {
                let km = &mods.iter().find(|m| &m.0 == kname).unwrap().1;
                eprintln!("kernels: {kname}");
                let ctx = (depth + 64).next_multiple_of(64);
                let mut net = CudaQwen2::new(&g, km, &m, ctx).unwrap();
                net.graphs = true;
                let prompt: Vec<u32> = (0..depth)
                    .map(|i| 1000 + (i * 7919 % 20000) as u32)
                    .collect();
                let d = {
                    let mut c = net.new_cache(ctx);
                    net.feed_batch(&prompt, 0, &mut c);
                    time(&mut || {
                        std::hint::black_box(net.forward_argmax(5, depth, &mut c));
                    })
                };
                let want = *nbs.iter().chain(&profs).max().unwrap();
                let mut slots = want;
                let mut p = loop {
                    match net.pool(slots, ctx) {
                        Ok(p) => break p,
                        Err(e) if slots > 1 => {
                            eprintln!("  pool of {slots} x {ctx}: {e}");
                            slots /= 2;
                        }
                        Err(e) => panic!("{e}"),
                    }
                };
                for s in 0..slots {
                    net.feed_slot(&mut p, s, &prompt, 0).unwrap();
                }
                eprintln!(
                    "depth {depth}: decode step (forward_argmax) {d:.3} ms; pool {slots} x {ctx}"
                );
                eprintln!("| depth | nb | gemvm max | ms/step | x solo | rows/s |");
                let rows = |nb: usize| -> Vec<SeqRow> {
                    (0..nb)
                        .map(|s| SeqRow {
                            token: 5,
                            pos: depth,
                            slot: s,
                            head: RowHead::Argmax,
                        })
                        .collect()
                };
                for &nb in nbs.iter().filter(|&&nb| nb <= slots) {
                    let rs = rows(nb);
                    for (&vm, &x) in vms.iter().flat_map(|v| xs.iter().map(move |x| (v, x))) {
                        net.bf.vm_max = vm;
                        net.bf.gemvmx_on = x == 1;
                        // (The graphs hold the kernels picked when made.)
                        p.graphs.clear();
                        let t = time(&mut || {
                            std::hint::black_box(net.step_rows(&mut p, &rs).unwrap());
                        });
                        eprintln!(
                            "| {depth} | {nb} | {vm} x{x} | {t:.3} | {:.2} | {:.0} |",
                            t / d,
                            nb as f64 * 1e3 / t
                        );
                    }
                }
                net.bf.vm_max = *vms.last().unwrap();
                net.bf.gemvmx_on = *xs.last().unwrap() == 1;
                for &nb in profs.iter().filter(|&&nb| nb <= slots) {
                    let tokens = vec![5u32; nb];
                    let at: Vec<RowAt> = (0..nb)
                        .map(|s| RowAt {
                            pos: depth as u32,
                            base: p.base(s) as u32,
                        })
                        .collect();
                    for round in 0..3 {
                        let tab = p.c.tab.as_ref().map(|t| t.len() / 4);
                        let b = p.c.b.as_mut().unwrap();
                        net.load_input(b, BatchIn::Tokens(&tokens)).unwrap();
                        b.upload_rows(&at, tab).unwrap();
                        let mut evs = vec![("start", g.record().unwrap())];
                        net.pass_at(
                            &mut p.c,
                            BatchIn::Loaded(nb),
                            Place::Rows,
                            Head::Sample,
                            Some((nb, nb)),
                            0,
                            &mut |n| {
                                evs.push((n, g.record()?));
                                Ok(())
                            },
                        )
                        .unwrap();
                        g.sync().unwrap();
                        if round < 2 {
                            continue;
                        }
                        let mut agg: Vec<(&str, f64, usize)> = Vec::new();
                        for i in 1..evs.len() {
                            let ms = evs[i - 1].1.ms_to(&evs[i].1).unwrap() as f64;
                            match agg.iter_mut().find(|a| a.0 == evs[i].0) {
                                Some(a) => {
                                    a.1 += ms;
                                    a.2 += 1
                                }
                                None => agg.push((evs[i].0, ms, 1)),
                            }
                        }
                        let total: f64 = agg.iter().map(|a| a.1).sum();
                        let segs: Vec<String> = agg
                            .iter()
                            .filter(|a| a.1 >= 0.005)
                            .map(|a| format!("{} {:.3}", a.0, a.1))
                            .collect();
                        eprintln!(
                            "prof depth {depth} nb {nb}: {total:.3} ms (no graph, {} events): {}",
                            evs.len() - 1,
                            segs.join(", ")
                        );
                    }
                }
            }
        }
    }

    /// `feed_slot`'s per-pass fixed cost t0 (spec sched-sjf-token-budget
    /// §10 risk 1; MEASURE, `--ignored --nocapture`): a prompt chunk of n
    /// tokens fed into one slot at position `depth` (the slot holds `depth`
    /// tokens first; the same rows rewritten each time), wall clock per call
    /// with a sync after it (what serve's `feed` sees), median of
    /// AXON_FEED_REPS (15) after 2 warm-ups, then a least-squares line
    /// t(n) = t0 + c n over the sizes. `AXON_STEP_MODEL` (the 0.5B by
    /// default), `AXON_FEED_N` ("1,16,64,128,256,512"), `AXON_FEED_DEPTHS`
    /// ("0,600,4096").
    #[test]
    #[ignore]
    fn pool_feed_cost() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let m = match std::env::var("AXON_STEP_MODEL") {
            Ok(p) => crate::gguf::load_with(&p, Some(false)).unwrap(),
            Err(_) => match crate::testutil::model() {
                Some(m) => m,
                None => return,
            },
        };
        let list = |var: &str, def: &str| -> Vec<usize> {
            std::env::var(var)
                .unwrap_or(def.into())
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        let ns = list("AXON_FEED_N", "1,16,64,128,256,512");
        let depths = list("AXON_FEED_DEPTHS", "0,600,4096");
        let reps = list("AXON_FEED_REPS", "15")[0];
        let km = Kernels::module(&g).unwrap();
        let nmax = *ns.iter().max().unwrap();
        let ctx = (depths.iter().max().unwrap() + nmax + 64).next_multiple_of(64);
        let mut net = CudaQwen2::new(&g, &km, &m, ctx).unwrap();
        net.graphs = true;
        let mut p = net.pool(1, ctx).unwrap();
        let gi = g.info().unwrap();
        eprintln!(
            "feed cost: {} ({}), {} ({} SMs), pass max {}",
            std::env::var("AXON_STEP_MODEL").unwrap_or("default 0.5B".into()),
            m.arch,
            gi.name,
            gi.sms,
            p.pass_max()
        );
        let toks: Vec<u32> = (0..ctx).map(|i| 1000 + (i * 7919 % 20000) as u32).collect();
        eprintln!("| depth | n | ms | us/token |");
        for &depth in &depths {
            if depth > 0 {
                net.feed_slot(&mut p, 0, &toks[..depth], 0).unwrap();
            }
            let mut pts = Vec::new();
            for &n in &ns {
                let chunk = &toks[depth..depth + n];
                let mut v: Vec<f64> = (0..reps + 2)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        net.feed_slot(&mut p, 0, chunk, depth).unwrap();
                        g.sync().unwrap();
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .skip(2)
                    .collect();
                v.sort_by(f64::total_cmp);
                let ms = v[v.len() / 2];
                eprintln!("| {depth} | {n} | {ms:.3} | {:.1} |", ms * 1e3 / n as f64);
                pts.push((n as f64, ms));
            }
            let k = pts.len() as f64;
            let (sx, sy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
            let sxx: f64 = pts.iter().map(|p| p.0 * p.0).sum();
            let sxy: f64 = pts.iter().map(|p| p.0 * p.1).sum();
            let c = (k * sxy - sx * sy) / (k * sxx - sx * sx);
            let t0 = (sy - c * sx) / k;
            eprintln!(
                "feed fit depth {depth}: t0 {t0:.3} ms + {:.2} us/token (n {:?})",
                c * 1e3,
                ns
            );
        }
    }

    /// The RAM tier's copies (`pool_page_io`, `serve --cache-ram`): a
    /// slot's whole pages copied out, the slot's rows then written over by
    /// another prompt (its pages released and taken again: the copies are
    /// ordered before), the pages copied into another slot (other physical
    /// pages) and the rest of the prompt fed there: that slot's KV bytes and
    /// greedy tokens == the request run alone, uninterrupted. f16 and q8;
    /// plain, paged and shuffled pools; qwen2.5, qwen3 and gemma3 (f16: it
    /// has no q8 GPU cache; its sliding-window layers keep every position).
    #[test]
    fn pool_pages_restore_exactly() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let km = Kernels::module(&g).unwrap();
        if !km.mma() {
            return;
        }
        let mut ms = models();
        ms.extend(crate::testutil::gemma3_model());
        let steps = 20;
        for m in ms {
            for kv in [CacheKv::F16, CacheKv::Q8 { group: 0 }] {
                let ctx = 320;
                let net = match CudaQwen2::with_kv(&g, &km, &m, ctx, kv, false) {
                    Ok(n) => n,
                    // gemma3 has no q8 cache on the GPU (refused at load).
                    Err(e) if m.arch == "gemma3" && kv != CacheKv::F16 => {
                        assert!(e.contains("no q8 KV cache"), "{e}");
                        continue;
                    }
                    Err(e) => panic!("{} {kv:?}: {e}", m.arch),
                };
                let v = net.vocab;
                // 3 whole pages and 11 positions below the last token.
                let prompt = ids(3 * PAGE + 12, 77, v);
                let n = prompt.len();
                let k = (n - 1) / PAGE;
                let (want, hist, want_kv) = solo(&net, ctx, &prompt, Kind::Greedy, steps);
                for lay in LAYS {
                    let what = format!("{} {kv:?} {lay:?}", m.arch);
                    let mut p = pool_of(&net, 3, ctx, lay);
                    net.feed_slot(&mut p, 2, &ids(70, 5, v), 0).unwrap();
                    net.feed_slot(&mut p, 0, &prompt[..n - 1], 0).unwrap();
                    let pb = net.pool_page_bytes(&p).expect("an image");
                    assert_eq!(pb, PAGE * net.cache_row_bytes(&p.c));
                    let mut host = g.host_alloc(k * pb).unwrap();
                    for i in 0..k {
                        match &p.pm {
                            // Odd pages by their physical id (PR C's
                            // page-level eviction), even ones by position.
                            Some(m) if i % 2 == 1 => {
                                let id = m.pages(0)[i];
                                net.pool_page_id_io(&p, id, &mut host, i * pb, false)
                            }
                            _ => net.pool_page_io(&p, 0, i, &mut host, i * pb, false),
                        }
                        .unwrap();
                    }
                    match &p.pm {
                        Some(m) => assert!(
                            net.pool_page_id_io(&p, m.total() as u32, &mut host, 0, false)
                                .is_err()
                        ),
                        None => assert!(net.pool_page_id_io(&p, 0, &mut host, 0, false).is_err()),
                    }
                    // Past what the slot holds: refused (paged), or past ctx.
                    if p.pm.is_some() {
                        assert!(net.pool_page_io(&p, 0, 4, &mut host, 0, false).is_err());
                    }
                    assert!(net.pool_page_io(&p, 0, 5, &mut host, 0, false).is_err());
                    // Slot 0's rows go, and are written over.
                    net.release(&mut p, 0, 0).unwrap();
                    net.feed_slot(&mut p, 0, &ids(n, 9, v), 0).unwrap();
                    // Restore into slot 1, feed the rest, decode.
                    assert_eq!(net.reserve(&mut p, 1, k * PAGE).unwrap(), 0);
                    for i in 0..k {
                        net.pool_page_io(&p, 1, i, &mut host, i * pb, true).unwrap();
                    }
                    net.feed_slot(&mut p, 1, &prompt[k * PAGE..n - 1], k * PAGE)
                        .unwrap();
                    let mut h = prompt.clone();
                    for (s, w) in want.iter().enumerate() {
                        let row = SeqRow {
                            token: h[h.len() - 1],
                            pos: h.len() - 1,
                            slot: 1,
                            head: RowHead::Argmax,
                        };
                        let got = net.step_rows(&mut p, &[row]).unwrap();
                        assert_eq!(&got[0], w, "{what}: step {s}");
                        let RowOut::Pick(t) = got[0] else {
                            unreachable!()
                        };
                        h.push(t);
                    }
                    assert_eq!(h, hist, "{what}: tokens");
                    assert!(
                        pool_bytes(&net, &p, 1, hist.len() - 1) == want_kv,
                        "{what}: KV bytes"
                    );
                }
            }
        }
    }

    /// Anatomy of a prompt feed pass (MEASURE, `--ignored --nocapture`;
    /// the H100 prefill-anatomy session, spec pick-20261026-fable §(d)): a
    /// chunk of n tokens fed into one slot of a paged pool at position
    /// `depth` (as serve's `feed` does: `feed_slot`, one pass for n <= the
    /// pool's pass), per (depth, n), medians of AXON_FEED_REPS (9) after 2
    /// warm-ups, wall / graph / enqueue timed in turn every repetition:
    /// - `wall`: `feed_slot` + sync (what serve's step pays);
    /// - `enq`: host time to enqueue the pass (load_input + `pass_at`, no
    ///   sync), and `wait` the sync after it;
    /// - `graph`: the same pass captured in a CUDA graph (input loaded
    ///   outside it) and replayed + sync: the kernels without host launches,
    ///   the floor a graph-captured feed could reach (a bucketed scheme
    ///   would also have to pass the position through a buffer); `wall -
    ///   graph` = the launch + gap share;
    /// - the per-kernel profile: one pass without graphs, an event after
    ///   each segment (`pass_at`'s hook), summed by class: GEMM (q, k,
    ///   v4/v6, qkv, wo, gate, gate_up, down, down4/down6), attention
    ///   (rope_kv, attn, combine), other (embed, rope, rmsnorm, post_norm,
    ///   swiglu, head); an unknown segment panics. `ev` is their total
    ///   (event timeline, includes in-segment gaps).
    ///
    /// `AXON_STEP_MODEL` (the 0.5B by default), `AXON_FEED_N`
    /// ("16,64,128,256,384,512,768"), `AXON_FEED_DEPTHS`
    /// ("0,1000,2000,4000,6000"). Lines start with `ANAT` (one table row
    /// per (depth, n)) and `ANATSEG` (every segment's ms).
    #[test]
    #[ignore]
    fn pool_feed_anatomy() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let m = match std::env::var("AXON_STEP_MODEL") {
            Ok(p) => crate::gguf::load_with(&p, Some(false)).unwrap(),
            Err(_) => match crate::testutil::model() {
                Some(m) => m,
                None => return,
            },
        };
        let list = |var: &str, def: &str| -> Vec<usize> {
            std::env::var(var)
                .unwrap_or(def.into())
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        let ns = list("AXON_FEED_N", "16,64,128,256,384,512,768");
        let depths = list("AXON_FEED_DEPTHS", "0,1000,2000,4000,6000");
        let reps = list("AXON_FEED_REPS", "9")[0];
        let km = Kernels::module(&g).unwrap();
        let nmax = *ns.iter().max().unwrap();
        let ctx = (depths.iter().max().unwrap() + nmax + 64).next_multiple_of(64);
        let mut net = CudaQwen2::new(&g, &km, &m, ctx).unwrap();
        net.graphs = true;
        let mut p = net.pool(1, ctx).unwrap();
        let pass = p.pass_max();
        let gi = g.info().unwrap();
        eprintln!(
            "feed anatomy: {} ({}), {} ({} SMs), pass max {pass}, paged {}",
            std::env::var("AXON_STEP_MODEL").unwrap_or("default 0.5B".into()),
            m.arch,
            gi.name,
            gi.sms,
            p.c.tab.is_some()
        );
        // Every segment `pass_at` names on a dense pass (batch.rs `on(..)`),
        // mapped explicitly: an unknown name panics rather than landing in
        // "other" (v6/v4, down6/down4: the Q6_K / Q4_K products, the first
        // rehearsal's misclassification).
        let class = |seg: &str| match seg {
            "q" | "k" | "v4" | "v6" | "qkv" | "wo" | "gate" | "gate_up" | "down" | "down4"
            | "down6" => 0,
            "rope_kv" | "attn" | "combine" => 1,
            "embed" | "rope" | "rmsnorm" | "post_norm" | "swiglu" | "head" => 2,
            s => panic!("pool_feed_anatomy: unclassified segment {s:?}"),
        };
        let med = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let toks: Vec<u32> = (0..ctx).map(|i| 1000 + (i * 7919 % 20000) as u32).collect();
        eprintln!(
            "ANAT | depth | n | wall ms | enq ms | wait ms | graph ms | ev ms | gemm ms | attn ms | \
             other ms | launch+gaps ms (wall - graph) |"
        );
        for &depth in &depths {
            if depth > 0 {
                net.feed_slot(&mut p, 0, &toks[..depth], 0).unwrap();
            }
            for &n in ns.iter().filter(|&&n| n <= pass) {
                let chunk = &toks[depth..depth + n];
                // Pages for depth + n (and the rows the passes below rewrite).
                net.feed_slot(&mut p, 0, chunk, depth).unwrap();
                let base = p.base(0);
                let place = Place::Seq { start: depth, base };
                // The graph first: then wall, graph replay and enqueue are
                // timed in turn every repetition (drift hits all three alike;
                // wall - graph decides the launch share).
                let b = p.c.b.as_mut().unwrap();
                net.load_input(b, BatchIn::Tokens(chunk)).unwrap();
                g.sync().unwrap();
                let c = &mut p.c;
                let gr = g
                    .capture(|| {
                        net.pass_at(c, BatchIn::Loaded(n), place, Head::No, None, 0, &mut |_| {
                            Ok(())
                        })
                    })
                    .unwrap();
                let (mut wall, mut graph) = (Vec::new(), Vec::new());
                let (mut enq, mut wait) = (Vec::new(), Vec::new());
                for i in 0..reps + 2 {
                    let t = std::time::Instant::now();
                    net.feed_slot(&mut p, 0, chunk, depth).unwrap();
                    let w = t.elapsed().as_secs_f64() * 1e3;
                    // The replay reads b.tokens: the chunk's, loaded above and
                    // rewritten with the same tokens by every feed.
                    let t = std::time::Instant::now();
                    // SAFETY: the graph's buffers are the pool's and the
                    // model's, alive and unmoved for its whole life here.
                    unsafe { gr.launch().unwrap() };
                    g.sync().unwrap();
                    let gm = t.elapsed().as_secs_f64() * 1e3;
                    let t = std::time::Instant::now();
                    let b = p.c.b.as_mut().unwrap();
                    net.load_input(b, BatchIn::Tokens(chunk)).unwrap();
                    net.pass_at(
                        &mut p.c,
                        BatchIn::Loaded(n),
                        place,
                        Head::No,
                        None,
                        0,
                        &mut |_| Ok(()),
                    )
                    .unwrap();
                    let e = t.elapsed().as_secs_f64() * 1e3;
                    g.sync().unwrap();
                    if i >= 2 {
                        wall.push(w);
                        graph.push(gm);
                        enq.push(e);
                        wait.push(t.elapsed().as_secs_f64() * 1e3 - e);
                    }
                }
                drop(gr);
                let mut agg: Vec<(&str, f64)> = Vec::new();
                for round in 0..3 {
                    let b = p.c.b.as_mut().unwrap();
                    net.load_input(b, BatchIn::Tokens(chunk)).unwrap();
                    g.sync().unwrap();
                    let mut evs = vec![("start", g.record().unwrap())];
                    net.pass_at(
                        &mut p.c,
                        BatchIn::Loaded(n),
                        place,
                        Head::No,
                        None,
                        0,
                        &mut |s| {
                            evs.push((s, g.record()?));
                            Ok(())
                        },
                    )
                    .unwrap();
                    g.sync().unwrap();
                    if round < 2 {
                        continue;
                    }
                    for i in 1..evs.len() {
                        let ms = evs[i - 1].1.ms_to(&evs[i].1).unwrap() as f64;
                        match agg.iter_mut().find(|a| a.0 == evs[i].0) {
                            Some(a) => a.1 += ms,
                            None => agg.push((evs[i].0, ms)),
                        }
                    }
                }
                let mut cls = [0.0f64; 3];
                for (seg, ms) in &agg {
                    cls[class(seg)] += ms;
                }
                let ev: f64 = cls.iter().sum();
                let (w, gm) = (med(wall), med(graph));
                eprintln!(
                    "ANAT | {depth} | {n} | {w:.3} | {:.3} | {:.3} | {gm:.3} | {ev:.3} | {:.3} | \
                     {:.3} | {:.3} | {:.3} |",
                    med(enq),
                    med(wait),
                    cls[0],
                    cls[1],
                    cls[2],
                    w - gm
                );
                let segs: Vec<String> = agg.iter().map(|(s, ms)| format!("{s} {ms:.3}")).collect();
                eprintln!("ANATSEG depth {depth} n {n}: {}", segs.join(", "));
            }
        }
    }
}
