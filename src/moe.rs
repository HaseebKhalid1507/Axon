//! A MoE model (qwen3moe, gpt-oss) with attention, norms, routers, embedding and head on the
//! GPU and the experts on the CPU (r11 stage 2; llama.cpp's `--cpu-moe`).
//!
//! The GPU half is a `CudaQwen2` without dense FFNs (`with_kv_moe`: its
//! layers' `Ffn::Moe` hold the routers); the CPU half is the experts alone
//! (`Qwen2::new_experts`: r8-repacked, the attention never read). Per layer
//! and step: attention and router on the GPU, the normed states, expert ids
//! and weights down to the host, the experts on the CPU pool, y back up
//! (`cuda::qwen2::moe`). All KV is on the GPU.
//!
//! Numerics: the attention is the GPU's (batch-invariant), the router
//! `moe_route` (per token), the experts the CPU's stage-1 kernels given the
//! GPU's routing (per token, whatever the batch). So decode, `feed_batch`
//! and verify give a token the same bits: chat's cache reuse equals a fresh
//! prefill and drafting is lossless. Against the CPU-only model it is
//! graded, as the GPU is (tests).
//!
//! gpt-oss runs the same way (stage 1): its windowed attention with sinks
//! is cuda/oss.cu's (the model's module, `Kernels::module_for`), its biased
//! router moe.cu's `moe_router` (`MoeKind::Oai`), and its MXFP4 experts are read in place
//! from the mapping (`Qwen2::new_experts`: no repack, no copy). With
//! `--gpu-experts`, resident layers take oss.cu's MXFP4 twins (bias
//! epilogues, `swiglu_oai`), the CPU's bits as for the other kinds.
//!
//! Threads: as the hybrid's, strictly sequential: the thread that opened
//! the GPU drives the CPU pool for the experts between the GPU's segments.

use crate::cuda::qwen2::experts::{self, GpuExperts, ResBufs, Resident};
use crate::cuda::qwen2::mla::MlaBufs;
use crate::cuda::qwen2::moe::{MoeBufs, MoeKind};
use crate::cuda::qwen2::pages::{self, PAGE};
use crate::cuda::qwen2::slots::{CudaPool, SERVE_GRAPH_BYTES};
use crate::cuda::qwen2::{CacheKv, CudaCache, CudaQwen2, Head};
use crate::cuda::{Gpu, Module};
use crate::gguf::Model;
use crate::lm::{BatchLm, Lm, PoolAsk, PoolPages, RowOut, SeqRow, StepError};
use crate::model::{MoeRoute, Qwen2};

pub(crate) struct MoeQwen3<'m, 'g> {
    gpu: CudaQwen2<'g>,
    cpu: Qwen2<'m>,
    kind: MoeKind<'g>,
    /// The context its caches are planned for (with `fit`, maybe less than
    /// asked).
    pub(crate) ctx: usize,
    /// The MoE layers whose experts are resident on the GPU
    /// (`--gpu-experts`; deepseek2, qwen3moe and gpt-oss), and why there are none if
    /// some were asked for.
    res: Option<Resident<'g>>,
    res_note: Option<String>,
    dev: &'g Gpu,
    /// The router module's `Module::src_hash` (moe.cu; deepseek2's mla.cu,
    /// whose kernels also write its cache): the cache image's identity
    /// (`kv_ident`), beside the GPU half's own module.
    router_hash: u128,
    /// The CPU experts' numerics as built (`identity::cpu`: FMA, r8 or
    /// per-row): the cache image's identity too.
    cpu_numerics: String,
}

/// The GPU cache and the experts' exchange scratch.
pub(crate) struct MoeCache<'g> {
    /// Before `c`: its graphs hold the cache's addresses. A pool's slot
    /// view (`BatchLm::slot_cache`) holds a one-token scratch here: its
    /// decode steps and their graphs, as a plain cache's.
    s: Scratch<'g>,
    /// A slot view's batched passes (prefill, verify) run on its pool's
    /// scratch, lent here (`BatchLm::lend_scratch`); None otherwise. Never
    /// a decode step's: the pool's scratch holds no decode graphs (they
    /// hold the cache's addresses, guarded only by its `graph_gen`).
    lent: Option<Scratch<'g>>,
    c: CudaCache<'g>,
}

/// A slot pool of a MoE model (qwen3moe, gpt-oss; `BatchLm`): the GPU
/// half's pool (pages, table, batch scratch, step graphs) and the experts'
/// exchange scratch for its passes of up to `p.pass_max()` tokens. Paged
/// only. Its KV is the GPU half's ordinary K/V rows, so paging, sharing
/// and the RAM tier's page copies are the GPU half's calls on `p`. A step
/// is the dense pool's (`Place::Rows`) with the MoE layers' FFN hooked in
/// (`moe_pool_step`), so every row's bits are its sequence's alone.
pub struct MoePool<'g> {
    /// First: its step graphs go before `s`'s buffers, which they hold.
    pub(crate) p: CudaPool<'g>,
    /// None while lent to a slot view (`lend_scratch`).
    s: Option<Scratch<'g>>,
}

/// A cache's scratch, by `MoeKind`: deepseek2's MLA layers have their own.
/// Either kind carries the resident experts' scratch if any are.
enum Scratch<'g> {
    Moe(MoeBufs<'g>, Option<ResBufs<'g>>),
    Mla(Box<MlaBufs<'g>>, Option<ResBufs<'g>>),
}

/// A pass `MoeQwen3::run` dispatches: a decode step (token, pos) or
/// `moe_tokens`' (tokens, start, head).
enum Pass<'a> {
    Step(u32, usize),
    Tokens(&'a [u32], usize, Head),
}

#[cfg(test)]
impl<'g> MoeCache<'g> {
    /// The GPU cache and the qwen3moe-style scratch.
    pub(crate) fn moe_parts(&mut self) -> (&mut CudaCache<'g>, &mut MoeBufs<'g>) {
        match &mut self.s {
            Scratch::Moe(mb, _) => (&mut self.c, mb),
            Scratch::Mla(..) => panic!("an MLA cache"),
        }
    }
}

impl<'m, 'g> MoeQwen3<'m, 'g> {
    /// `m` (a qwen3moe, gpt-oss or deepseek2 model) with its attention on
    /// `gpu` (a `max_ctx` cache of type `kv`; with `fit` a shorter one if
    /// that doesn't fit) and its experts on the CPU. `module` is the
    /// model's kernel module, `router` `Kernels::moe_module_for(m)`.
    /// `q6k8`: the Q6_K prefill copy now (as `CudaQwen2::with_kv_q6k8`).
    /// The tests'; the product passes `--gpu-experts` (`new_with`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        gpu: &'g Gpu,
        module: &'g Module<'g>,
        router: &'g Module<'g>,
        m: &'m Model,
        max_ctx: usize,
        kv: CacheKv,
        fit: bool,
        q6k8: bool,
    ) -> Result<MoeQwen3<'m, 'g>, String> {
        Self::new_with(
            gpu,
            module,
            router,
            m,
            max_ctx,
            kv,
            fit,
            q6k8,
            GpuExperts::from_env()?,
        )
    }

    /// `new` with `want` MoE layers' experts resident on the GPU (deepseek2;
    /// the default `N(0)` is `new`'s behaviour). Residency never changes
    /// a bit (the twins: `cuda::qwen2::experts`); where it couldn't keep
    /// them, it falls back to none and says why (`describe`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with(
        gpu: &'g Gpu,
        module: &'g Module<'g>,
        router: &'g Module<'g>,
        m: &'m Model,
        max_ctx: usize,
        kv: CacheKv,
        fit: bool,
        q6k8: bool,
        want: GpuExperts,
    ) -> Result<MoeQwen3<'m, 'g>, String> {
        Self::new_placed(gpu, module, router, m, max_ctx, kv, fit, q6k8, want, None)
    }

    /// `new_with`, the resident experts placed after `pool` (a serving slot
    /// pool, `place_resident`) instead of one cache of the context.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_placed(
        gpu: &'g Gpu,
        module: &'g Module<'g>,
        router: &'g Module<'g>,
        m: &'m Model,
        max_ctx: usize,
        kv: CacheKv,
        fit: bool,
        q6k8: bool,
        want: GpuExperts,
        pool: Option<PoolAsk>,
    ) -> Result<MoeQwen3<'m, 'g>, String> {
        let repack = std::env::var("AXON_REPACK").map_or(true, |v| v != "0");
        let env = TwinEnv {
            repack,
            cpu_fused: crate::vmath::fused(),
            ram: None,
        };
        Self::new_inner(
            gpu, module, router, m, max_ctx, kv, fit, q6k8, want, pool, env,
        )
    }

    /// `new_placed` under `env` (tests force the refusals with it). The CPU
    /// half is built exactly once, after the placement: a build releases an
    /// in-memory model's bytes (`Model::release`), so neither a second build
    /// nor an upload may come after it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_inner(
        gpu: &'g Gpu,
        module: &'g Module<'g>,
        router: &'g Module<'g>,
        m: &'m Model,
        max_ctx: usize,
        kv: CacheKv,
        fit: bool,
        q6k8: bool,
        want: GpuExperts,
        pool: Option<PoolAsk>,
        env: TwinEnv,
    ) -> Result<MoeQwen3<'m, 'g>, String> {
        // No residency asked: refuse on RAM before touching VRAM, as before.
        if want == GpuExperts::N(0) {
            crate::model::moe_check_ram(m, false)?;
        }
        let net = CudaQwen2::with_kv_moe(gpu, module, m, max_ctx, kv, fit, q6k8)?;
        let kind = MoeKind::new(m, router, module)?;
        let (res, res_note) = match want {
            GpuExperts::N(0) => (None, None),
            _ => match place_resident(&net, &kind, gpu, module, m, want, pool, env) {
                Ok(r) if !r.which().is_empty() => (Some(r), None),
                Ok(_) => (None, Some("none fit".to_string())),
                Err(e) => (None, Some(e)),
            },
        };
        let skip = res.as_ref().map_or(Vec::new(), |r| r.which());
        // The RAM check first (metadata only): a refusal leaves `m` whole, so
        // a caller can still build it on the CPU.
        if want != GpuExperts::N(0) {
            crate::model::moe_check_ram_keep(m, env.repack, &skip, env.ram)?;
        }
        // The resident layers' experts live on the GPU now: release their
        // host bytes (on a mapped file that drops this process's resident
        // pages, the page cache stays reclaimable; on a copy it frees the
        // memory). Nothing reads them again: the CPU half doesn't build them
        // (`new_experts_except`), and residency is final here.
        for t in &m.tensors {
            if crate::model::MOE_EXPS.iter().any(|s| t.name.ends_with(s))
                && usize::try_from(t.layer).is_ok_and(|l| skip.contains(&l))
            {
                m.release(t);
            }
        }
        // What the CPU half reads (AXON_REPACK) as it builds, read with it.
        let cpu_numerics = crate::identity::cpu();
        let cpu = Qwen2::new_experts_except(m, &skip);
        Ok(MoeQwen3 {
            ctx: net.ctx,
            gpu: net,
            cpu,
            kind,
            res,
            res_note,
            dev: gpu,
            router_hash: router.src_hash(),
            cpu_numerics,
        })
    }
}

/// What residency's bit identity depends on (#121 item 5): whether the CPU
/// experts repack (AXON_REPACK) and the host's `vmath::fused()`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TwinEnv {
    pub repack: bool,
    pub cpu_fused: bool,
    /// Tests: the RAM available to the kept-layers check (None: the live
    /// figure, `gguf::mem::avail`).
    pub ram: Option<u64>,
}

/// The resident layers `want` asks for that fit after a cache of `net`'s
/// planned context (ctx first), or after `pool` (a serving slot pool: its
/// pages first), smallest first, uploaded from the mapping; Err if
/// residency can't keep the CPU's bits here or isn't supported. Reads the
/// model before any CPU build (which may release its bytes).
#[allow(clippy::too_many_arguments)]
fn place_resident<'g>(
    net: &CudaQwen2<'g>,
    kind: &MoeKind<'g>,
    gpu: &'g Gpu,
    module: &'g Module<'g>,
    m: &Model,
    want: GpuExperts,
    pool: Option<PoolAsk>,
    env: TwinEnv,
) -> Result<Resident<'g>, String> {
    {
        let all = expert_layers(m);
        let d = net.moe.expect("a mixture-of-experts model");
        // Layer l's routed experts' weight types.
        let types = |l: usize| {
            (m.tensors.iter())
                .filter(move |t| {
                    t.layer == l as i32
                        && crate::model::MOE_EXPS.iter().any(|s| t.name.ends_with(s))
                })
                .map(|t| t.qtype.id)
        };
        // Layers with a weight type the twins don't cover stay on the CPU
        // (rather than refusing every layer at that one's upload).
        let twins: Vec<usize> = (all.iter().copied())
            .filter(|&l| types(l).all(|q| crate::cuda::qwen2::twin_type(q).is_ok()))
            .collect();
        // The twins' conditions, by the types they'd run: the r8 types need
        // the CPU's repack and tensor cores; MXFP4 (gpt-oss) neither.
        let qts: Vec<u32> = twins.iter().flat_map(|&l| types(l)).collect();
        let repack_needed = qts.iter().any(|&q| q != crate::quant::MXFP4);
        experts::twin_identity(
            repack_needed,
            env.repack,
            env.cpu_fused,
            crate::vmath::fused(),
        )?;
        let cc = gpu.info()?.cc;
        for &q in &qts {
            experts::twin_gemm_ok_for(cc, q)?;
        }
        // Each layer's device bytes as uploaded (`LayerPlan`: MXFP4 in the
        // twin's layout, with gpt-oss's biases), and the most an upload
        // stages besides; every refusal here, before any byte goes up.
        let mut layers: Vec<(usize, usize)> = Vec::new();
        let mut staged = 0;
        for &l in &twins {
            let p = experts::LayerPlan::new(m, l, d.k)?;
            layers.push((l, p.bytes));
            staged = staged.max(p.transient);
        }
        let dim = net.dim;
        // A serving pool first (M3a): the free memory with the pool serve
        // makes (`new_pool_paged` at the context: its pages, the sink, its
        // table and batch scratch), its slot view (`slot_cache`) and both
        // MoE scratches, less their resident experts' buffers and the
        // graphs serve plans for (`SERVE_GRAPH_BYTES`). Measured, as the
        // cache below: the pool serve then plans (`serve::moe_paged_plan`)
        // fits beside the experts placed here.
        let res_bytes = |max: usize| ResBufs::bytes(max, dim, d.ffn, d.k);
        let free = match (pool, kind) {
            (Some(_), MoeKind::Mla(_)) => {
                return Err("deepseek2: no slot pool to place experts beside (M9b)".into());
            }
            (Some(a), _) => {
                let p = net.pool_with(a.slots, net.ctx, Some(a.pages_at(net.ctx)), None)?;
                let _view = net.slot_view_bare(&p, 0)?;
                let max = p.pass_max();
                let _mb = net.moe_bufs(max)?;
                let _m1 = net.moe_bufs(1)?;
                (gpu.info()?.free_bytes as usize)
                    .saturating_sub(res_bytes(max) + res_bytes(1) + SERVE_GRAPH_BYTES)
            }
            // ctx first: the free memory with one cache of the planned
            // context (the GPU cache and the kind's scratch, as `new_cache`
            // makes).
            (None, _) => {
                let probe = Lm::new_cache(net, net.ctx);
                let max = CudaQwen2::batch_max(&probe);
                // The scratch is held while free memory is read.
                let f = match kind {
                    MoeKind::Mla(_) => {
                        let _mb = net.mla_bufs(max, net.ctx)?;
                        gpu.info()?.free_bytes
                    }
                    _ => {
                        let _mb = net.moe_bufs(max)?;
                        gpu.info()?.free_bytes
                    }
                } as usize;
                f.saturating_sub(res_bytes(max))
            }
        };
        // The last layer's upload stages its rows next to every layer placed.
        let budget = free.saturating_sub(RESIDENT_HEADROOM + staged);
        let pick = experts::place(&layers, want, budget);
        if let GpuExperts::N(n) = want
            && pick.len() < n
        {
            // What was placed first: the serving pool's pages, or one cache.
            let after = match pool {
                Some(a) => format!("the slot pool's {} KV pages", a.pages_at(net.ctx)),
                None => format!("a ctx-{} cache", net.ctx),
            };
            match n > all.len() {
                true => eprintln!(
                    "moe:         --gpu-experts {n}: the model has {} MoE layers; {} fit after \
                     {after}",
                    all.len(),
                    pick.len(),
                ),
                false => eprintln!(
                    "moe:         --gpu-experts {n}: {} fit after {after}",
                    pick.len(),
                ),
            }
        }
        let r = Resident::upload(gpu, module, m, net.n_layers, &pick, d.k)?;
        debug_assert_eq!(
            r.bytes(),
            (layers.iter())
                .filter(|(l, _)| pick.contains(l))
                .map(|e| e.1)
                .sum::<usize>(),
            "the plan's device bytes are the upload's"
        );
        for l in r.which() {
            let ex = r.get(l).expect("resident");
            experts::twin_identity(ex.repack_needed(), env.repack, env.cpu_fused, ex.fused())?;
        }
        Ok(r)
    }
}

impl<'g> MoeQwen3<'_, 'g> {
    /// The GPU half (identity, profiles).
    pub(crate) fn gpu_net(&self) -> &CudaQwen2<'g> {
        &self.gpu
    }

    pub(crate) fn kv_name(&self) -> &'static str {
        self.gpu.kv_name()
    }

    /// One line for the banner.
    pub(crate) fn describe(&self, max_ctx: usize) -> String {
        let d = self.gpu.moe.expect("a mixture-of-experts model");
        let n = self.gpu.mla_moe_layers().unwrap_or(self.gpu.n_layers);
        let res = match (&self.res, &self.res_note) {
            (Some(r), _) => format!(
                "; {} of {n} expert layers resident on the GPU ({:.2} GiB)",
                r.which().len(),
                r.bytes() as f64 / (1u64 << 30) as f64
            ),
            (None, Some(e)) => format!("; no experts resident: {e}"),
            _ => String::new(),
        };
        format!(
            "attention + router on the GPU ({:.2} GiB, ctx {max_ctx}), {} experts x {} \
             layers on the CPU (top-{}){res}",
            self.gpu.weight_bytes() as f64 / (1u64 << 30) as f64,
            d.n_expert,
            n - self.resident_layers().len(),
            d.k
        )
    }

    /// The resident layers (`--gpu-experts`).
    pub fn resident_layers(&self) -> Vec<usize> {
        self.res.as_ref().map_or(Vec::new(), |r| r.which())
    }

    fn die(e: String) -> ! {
        panic!("CUDA: {e}")
    }

    /// The CPU experts of a layer for nb tokens (token major in and out).
    fn experts(&self, l: usize, h: &[f32], ids: &[i32], w: &[f32], y: &mut [f32]) {
        let dim = self.gpu.dim;
        let nb = h.len() / dim;
        if nb == 1 {
            self.cpu.moe_layer(l, h, ids, w, y);
            return;
        }
        let k = ids.len() / nb;
        let route = |t: usize| -> MoeRoute {
            (
                ids[t * k..(t + 1) * k]
                    .iter()
                    .map(|&e| e as usize)
                    .collect(),
                w[t * k..(t + 1) * k].to_vec(),
            )
        };
        let hs: Vec<&[f32]> = h.chunks_exact(dim).collect();
        let routes: Vec<MoeRoute> = (0..nb).map(route).collect();
        let yc = self.cpu.moe_layer_batch(l, &hs, &routes);
        transpose_tiled(&yc, nb, dim, y);
    }

    /// Every pass, by kind: the one dispatch. Steps return nothing.
    fn run(&self, c: &mut MoeCache<'g>, p: Pass) -> (Vec<u32>, Vec<f32>) {
        self.try_run(c, p).unwrap_or_else(|e| Self::die(e))
    }

    /// `run`, its error returned (a slot view's batched pass without the
    /// pool's scratch: `lend_scratch` first).
    fn try_run(&self, c: &mut MoeCache<'g>, p: Pass) -> Result<(Vec<u32>, Vec<f32>), String> {
        let mut ex =
            |l: usize, h: &[f32], i: &[i32], w: &[f32], y: &mut [f32]| self.experts(l, h, i, w, y);
        let g = &self.gpu;
        let none = |r: Result<(), String>| r.map(|_| (Vec::new(), Vec::new()));
        // A slot view's batched passes on its pool's scratch, lent; decode
        // steps always on the cache's own (its graphs).
        let s = match (&p, c.lent.as_mut()) {
            (Pass::Tokens(..), Some(l)) => l,
            _ => &mut c.s,
        };
        match (&self.kind, s, p) {
            (MoeKind::Mla(xf), Scratch::Mla(xb, rb), Pass::Step(t, pos)) => {
                let res = self.res.as_ref().zip(rb.as_ref());
                none(g.mla_step(xf, &mut c.c, xb, t, pos, &mut ex, res))
            }
            (MoeKind::Mla(xf), Scratch::Mla(xb, rb), Pass::Tokens(ts, start, head)) => {
                let res = self.res.as_ref().zip(rb.as_ref());
                g.mla_tokens(xf, &mut c.c, xb, ts, start, head, &mut ex, res)
            }
            (k, Scratch::Moe(mb, rb), Pass::Step(t, pos)) => {
                let res = self.res.as_ref().zip(rb.as_ref());
                none(g.moe_step(k, &mut c.c, mb, t, pos, Head::Argmax, &mut ex, res))
            }
            (k, Scratch::Moe(mb, rb), Pass::Tokens(ts, start, head)) => {
                let res = self.res.as_ref().zip(rb.as_ref());
                g.moe_tokens(k, &mut c.c, mb, ts, start, head, &mut ex, res)
            }
            _ => unreachable!("a cache of another kind"),
        }
    }

    fn step(&self, token: u32, pos: usize, c: &mut MoeCache<'g>) {
        self.run(c, Pass::Step(token, pos));
    }

    fn tokens(
        &self,
        tokens: &[u32],
        start: usize,
        c: &mut MoeCache<'g>,
        head: Head,
    ) -> (Vec<u32>, Vec<f32>) {
        self.run(c, Pass::Tokens(tokens, start, head))
    }
}

/// VRAM left free after the resident experts (the driver, graphs, the
/// batch passes' transient buffers).
const RESIDENT_HEADROOM: usize = 512 << 20;

/// The MoE layers (those with routed experts), ascending.
fn expert_layers(m: &Model) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for t in &m.tensors {
        if crate::model::MOE_EXPS.iter().any(|s| t.name.ends_with(s))
            && let Ok(l) = usize::try_from(t.layer)
            && !v.contains(&l)
        {
            v.push(l);
        }
    }
    v.sort();
    v
}

/// y[t][r] = yc[r][t] (yc: dim rows of nb, y: nb rows of dim), in
/// parallel over blocks of `TILE` tokens, each copied in TILE x TILE tiles
/// (a row of yc read TILE floats at a time, not one per 4 * nb bytes).
fn transpose_tiled(yc: &[f32], nb: usize, dim: usize, y: &mut [f32]) {
    const TILE: usize = 32;
    assert!(yc.len() == nb * dim && y.len() == nb * dim);
    crate::pool::for_each_chunk_mut(y, TILE * dim, |c, ys| {
        let t0 = c * TILE;
        let nt = ys.len() / dim;
        for r0 in (0..dim).step_by(TILE) {
            let nr = TILE.min(dim - r0);
            for r in r0..r0 + nr {
                let src = &yc[r * nb + t0..r * nb + t0 + nt];
                for (j, &v) in src.iter().enumerate() {
                    ys[j * dim + r] = v;
                }
            }
        }
    });
}

impl<'g> crate::lm::Sealed for MoeQwen3<'_, 'g> {}
impl<'g> Lm for MoeQwen3<'_, 'g> {
    type Cache = MoeCache<'g>;

    fn vocab(&self) -> usize {
        self.gpu.vocab
    }

    fn new_cache(&self, max_ctx: usize) -> MoeCache<'g> {
        let c = Lm::new_cache(&self.gpu, max_ctx);
        let max = CudaQwen2::batch_max(&c);
        let rb = || match self.res.as_ref().and_then(|r| r.dims()) {
            Some((dim, ffn, k)) => ResBufs::new(self.dev, max, dim, ffn, k).map(Some),
            None => Ok(None),
        };
        let s = match self.kind {
            MoeKind::Mla(_) => self
                .gpu
                .mla_bufs(max, max_ctx)
                .and_then(|b| Ok(Scratch::Mla(Box::new(b), rb()?))),
            _ => self
                .gpu
                .moe_bufs(max)
                .and_then(|b| Ok(Scratch::Moe(b, rb()?))),
        }
        .unwrap_or_else(|e| Self::die(e));
        MoeCache { s, lent: None, c }
    }

    fn forward(&self, token: u32, pos: usize, c: &mut MoeCache<'g>) -> Vec<f32> {
        self.step(token, pos, c);
        self.gpu
            .moe_logits(&mut c.c)
            .unwrap_or_else(|e| Self::die(e))
    }

    fn forward_argmax(&self, token: u32, pos: usize, c: &mut MoeCache<'g>) -> u32 {
        self.step(token, pos, c);
        self.gpu.moe_pick(&mut c.c).unwrap_or_else(|e| Self::die(e))
    }

    fn feed_batch(&self, tokens: &[u32], start: usize, c: &mut MoeCache<'g>) {
        self.tokens(tokens, start, c, Head::No);
    }

    fn verify_argmax(&self, tokens: &[u32], start: usize, c: &mut MoeCache<'g>) -> Vec<u32> {
        self.tokens(tokens, start, c, Head::Argmax).0
    }

    fn prefill_logits(&self, tokens: &[u32], start: usize, c: &mut MoeCache<'g>) -> Vec<f32> {
        match tokens {
            [] => panic!("prefill_logits: no tokens"),
            [t] => self.forward(*t, start, c),
            _ => self.tokens(tokens, start, c, Head::Last).1,
        }
    }

    fn prefill_batch(&self) -> usize {
        self.gpu.prefill_batch()
    }
}

/// The cache image (kvsave: `chat --session`, `serve --cache-ram`): the
/// GPU half's rows, all of the KV (qwen3moe's and gpt-oss's K and V,
/// deepseek2's MLA latent rows). Nothing numeric runs to copy them, and
/// they are a function of the tokens alone (decode == batched prefill ==
/// verify, tests), so a restored cache continues as the unbroken one.
impl<'g> crate::kvsave::KvIo for MoeQwen3<'_, 'g> {
    /// The GPU half's identity (its module, architecture, KV type and
    /// shape; deepseek2's MLA rows too, which only this net images: mla.cu
    /// writes them), plus what else makes the rows' bits: the router module
    /// (moe.cu: the routing; mla.cu: deepseek2's attention as well) and the
    /// CPU experts' numerics (as the fingerprint's `cpu`: FMA, r8 or
    /// per-row), both feeding every layer after the first. Not the
    /// placement (`--gpu-experts`): resident layers run the twins, which
    /// give the CPU experts' bits (`experts::twin_identity` refuses
    /// residency where they wouldn't), so an image saved at one placement
    /// restores at any other.
    fn kv_ident(&self, c: &MoeCache<'g>) -> Option<serde_json::Value> {
        let mut id = self.gpu.image_ident(&c.c, true)?;
        let router = crate::cuda::numerics_tag(self.dev, self.router_hash).ok()?;
        id["backend"] = "cuda+cpu experts".into();
        id["router"] = router.into();
        id["cpu"] = self.cpu_numerics.clone().into();
        Some(id)
    }

    fn kv_save(
        &self,
        c: &MoeCache<'g>,
        lo: usize,
        hi: usize,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        self.gpu.save_kv(&c.c, lo, hi, out)
    }

    fn kv_load(
        &self,
        c: &mut MoeCache<'g>,
        lo: usize,
        hi: usize,
        src: &mut dyn std::io::Read,
    ) -> std::io::Result<()> {
        self.gpu.load_kv(&mut c.c, lo, hi, src)
    }

    fn kv_shape(&self) -> (usize, usize, usize) {
        self.gpu.kv_dims()
    }
}

impl<'g> MoeQwen3<'_, 'g> {
    /// Whether this model has a slot pool: qwen3moe and gpt-oss (their
    /// attention is the dense model's, which runs any rows of any
    /// sequences); deepseek2's MLA layers have no paged or multi-sequence
    /// pass yet.
    pub(crate) fn poolable(&self) -> Result<(), String> {
        match self.kind {
            MoeKind::Mla(_) => Err("deepseek2: no slot pool yet (MLA has no paged or \
                 multi-sequence pass): M9b"
                .into()),
            _ => Ok(()),
        }
    }

    /// The device bytes a serving pool's MoE scratch takes beside the GPU
    /// half's (`CudaQwen2::serve_paged_bytes`), for slots of up to `ctx`
    /// positions: the exchange buffers (and the resident experts', if any
    /// are) of the pool's passes and of its slot view's decode steps
    /// (`new_pool_with`, `slot_cache`).
    pub(crate) fn pool_scratch_bytes(&self, ctx: usize) -> usize {
        let res = self.res.as_ref().and_then(|r| r.dims());
        self.gpu.moe_pool_scratch_bytes(ctx, res)
    }

    /// Scratch for passes of up to `max` tokens of a qwen3moe / gpt-oss
    /// cache or pool: the exchange buffers and, with resident layers, their
    /// experts' (`new_cache`'s, in its order).
    fn moe_scratch(&self, max: usize) -> Result<Scratch<'g>, String> {
        let mb = self.gpu.moe_bufs(max)?;
        let rb = match self.res.as_ref().and_then(|r| r.dims()) {
            Some((dim, ffn, k)) => Some(ResBufs::new(self.dev, max, dim, ffn, k)?),
            None => None,
        };
        Ok(Scratch::Moe(mb, rb))
    }

    /// A paged pool of `pages` pages for `slots` sequences of up to `ctx`
    /// positions each (`shuffle`: pages handed out in a seeded random
    /// order), with the experts' scratch for its passes.
    pub(crate) fn new_pool_with(
        &self,
        slots: usize,
        ctx: usize,
        pages: usize,
        shuffle: Option<u64>,
    ) -> Result<MoePool<'g>, String> {
        self.poolable()?;
        let p = self.gpu.pool_with(slots, ctx, Some(pages), shuffle)?;
        let s = self.moe_scratch(p.pass_max())?;
        Ok(MoePool { p, s: Some(s) })
    }

    /// The pool's scratch (exchange buffers, resident experts' buffers), or
    /// why not: lent to a slot view.
    fn pool_scratch<'a>(
        &'a self,
        pool: &'a mut MoePool<'g>,
        what: &str,
    ) -> Result<
        (
            &'a mut CudaPool<'g>,
            &'a mut MoeBufs<'g>,
            crate::cuda::qwen2::mla::Res<'a, 'g>,
        ),
        String,
    > {
        match pool.s.as_mut() {
            Some(Scratch::Moe(mb, rb)) => {
                let res = self.res.as_ref().zip(rb.as_ref());
                Ok((&mut pool.p, mb, res))
            }
            Some(Scratch::Mla(..)) => unreachable!("an MLA pool"),
            None => Err(format!(
                "{what}: the pool's scratch is lent (`return_scratch` first)"
            )),
        }
    }
}

/// `axon serve`'s continuous batching for qwen3moe and gpt-oss
/// (specs/m3a-moe-pool-design.md): the GPU half's paged pool, its feeds and
/// steps the batched pass with the MoE layers' FFN hooked in, at any
/// placement of the experts (all on the CPU, all resident, mixed). Every
/// row's KV, logits, picks and candidates are its sequence's alone (the
/// `Lm` calls: `feed_batch`, `forward_argmax`, `forward_cands`), whatever
/// else is in the step and wherever the experts are. deepseek2: an Err
/// (`poolable`).
impl<'g> BatchLm for MoeQwen3<'_, 'g> {
    type Pool = MoePool<'g>;

    /// Paged only (AXON_PAGED_KV=0 is an Err): a page for every position
    /// of every slot.
    fn new_pool(&self, slots: usize, ctx: usize) -> Result<MoePool<'g>, String> {
        self.poolable()?;
        if !pages::paged_env() {
            return Err(
                "a mixture-of-experts model's slot pool is paged only (AXON_PAGED_KV=0)".into(),
            );
        }
        let pages = slots.saturating_mul(ctx.div_ceil(PAGE));
        self.new_pool_with(slots, ctx, pages, pages::shuffle_env())
    }

    fn new_pool_paged(
        &self,
        slots: usize,
        ctx: usize,
        pages: usize,
    ) -> Result<MoePool<'g>, String> {
        self.new_pool_with(slots, ctx, pages, pages::shuffle_env())
    }

    fn feed_slot(
        &self,
        pool: &mut MoePool<'g>,
        slot: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(), String> {
        let (p, mb, res) = self.pool_scratch(pool, "feed_slot")?;
        let mut ex =
            |l: usize, h: &[f32], i: &[i32], w: &[f32], y: &mut [f32]| self.experts(l, h, i, w, y);
        (self.gpu).moe_pool_feed(&self.kind, p, mb, slot, tokens, start, &mut ex, res)
    }

    fn step(&self, pool: &mut MoePool<'g>, rows: &[SeqRow]) -> Result<Vec<RowOut>, StepError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let (p, mb, res) = self.pool_scratch(pool, "step").map_err(StepError::Input)?;
        let mut ex =
            |l: usize, h: &[f32], i: &[i32], w: &[f32], y: &mut [f32]| self.experts(l, h, i, w, y);
        (self.gpu).moe_pool_step(&self.kind, p, mb, rows, &mut ex, res)
    }

    /// The slot's view (`slot_view_bare`: no batch scratch of its own) and
    /// a one-token scratch for its decode steps; its batched passes need
    /// the pool's (`lend_scratch`).
    fn slot_cache(&self, pool: &MoePool<'g>, slot: usize) -> Result<MoeCache<'g>, String> {
        let c = self.gpu.slot_view_bare(&pool.p, slot)?;
        let s = self.moe_scratch(1)?;
        Ok(MoeCache { s, lent: None, c })
    }

    /// `retarget_view`: the view's captured steps go (`drop_graphs` bumps
    /// its `graph_gen`, so its scratch's decode graphs go too).
    fn move_slot_cache(
        &self,
        pool: &MoePool<'g>,
        cache: &mut MoeCache<'g>,
        slot: usize,
    ) -> Result<(), String> {
        self.gpu.retarget_view(&pool.p, &mut cache.c, slot)
    }

    fn adopt(
        &self,
        pool: &mut MoePool<'g>,
        slot: usize,
        cache: &MoeCache<'g>,
        n: usize,
    ) -> Result<(), String> {
        self.gpu
            .adopt_cache(&mut pool.p, slot, &cache.c, n)
            .map(|_| ())
    }

    fn pass_max(&self, pool: &MoePool<'g>) -> usize {
        pool.p.pass_max()
    }

    fn reserve(&self, pool: &mut MoePool<'g>, slot: usize, hi: usize) -> Result<usize, String> {
        self.gpu.reserve(&mut pool.p, slot, hi)
    }

    fn release(&self, pool: &mut MoePool<'g>, slot: usize, lo: usize) -> Result<(), String> {
        self.gpu.release(&mut pool.p, slot, lo)
    }

    fn pages(&self, pool: &MoePool<'g>) -> Option<PoolPages> {
        pool.p.page_info()
    }

    fn slot_pages(&self, pool: &MoePool<'g>, slot: usize) -> Vec<u32> {
        pool.p.slot_pages(slot)
    }

    fn map_pages(&self, pool: &mut MoePool<'g>, slot: usize, pages: &[u32]) -> Result<(), String> {
        self.gpu.map_pages(&mut pool.p, slot, pages)
    }

    fn replace_pages(
        &self,
        pool: &mut MoePool<'g>,
        slot: usize,
        swaps: &[(usize, u32)],
    ) -> Result<(), String> {
        self.gpu.replace_pages(&mut pool.p, slot, swaps)
    }

    fn pin_page(&self, pool: &mut MoePool<'g>, page: u32) -> Result<(), String> {
        self.gpu.pin_page(&mut pool.p, page)
    }

    fn unpin_page(&self, pool: &mut MoePool<'g>, page: u32) -> Result<(), String> {
        self.gpu.unpin_page(&mut pool.p, page)
    }

    #[cfg(debug_assertions)]
    fn same_page_bytes(&self, pool: &MoePool<'g>, a: u32, b: u32) -> Result<bool, String> {
        self.gpu.same_page_bytes(&pool.p, a, b)
    }

    #[cfg(any(test, debug_assertions))]
    fn page_state(&self, pool: &MoePool<'g>, page: u32) -> Option<(u32, bool)> {
        pool.p.page_state(page)
    }

    fn busy_pages(&self, pool: &MoePool<'g>, busy: &[bool], mine: &[u32]) -> Option<usize> {
        pool.p.busy_pages(busy, mine)
    }

    fn excl_pages(&self, pool: &MoePool<'g>, slot: usize) -> Option<usize> {
        pool.p.excl_pages(slot)
    }

    #[cfg(debug_assertions)]
    fn assert_writable(&self, pool: &MoePool<'g>, slot: usize, lo: usize, hi: usize) {
        pool.p.assert_writable(slot, lo, hi)
    }

    #[cfg(debug_assertions)]
    fn check_pages(&self, pool: &MoePool<'g>) {
        pool.p.check_pages()
    }

    /// The GPU half's batch scratch and the experts' (both the pool's, moved
    /// together: the pool's step graphs hold their addresses, which don't
    /// move) to `cache`, the pool's slot view.
    fn lend_scratch(&self, pool: &mut MoePool<'g>, cache: &mut MoeCache<'g>) -> Result<(), String> {
        if cache.lent.is_some() {
            // Lent already: to this view (a pool's scratch is in one place).
            debug_assert!(pool.s.is_none(), "a view holding another pool's scratch");
            return Ok(());
        }
        if pool.s.is_none() {
            return Err("lend_scratch: the pool's scratch is lent".into());
        }
        self.gpu.lend_scratch(&mut pool.p, &mut cache.c)?;
        cache.lent = pool.s.take();
        Ok(())
    }

    fn return_scratch(
        &self,
        pool: &mut MoePool<'g>,
        cache: &mut MoeCache<'g>,
    ) -> Result<(), String> {
        if pool.s.is_some() {
            debug_assert!(
                cache.lent.is_none(),
                "a view holding another pool's scratch"
            );
            return Ok(());
        }
        if cache.lent.is_none() {
            return Err("return_scratch: the view holds no scratch".into());
        }
        self.gpu.return_scratch(&mut pool.p, &mut cache.c)?;
        pool.s = cache.lent.take();
        Ok(())
    }
}

#[cfg(test)]
mod pool_tests;

#[cfg(test)]
mod ds2_tests;
#[cfg(test)]
mod kv_tests;
#[cfg(test)]
mod ossres_tests;
#[cfg(test)]
mod q3res_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod oss_tests;

#[cfg(test)]
mod oss_s0_tests;

#[cfg(test)]
mod router_legacy_tests;
