//! qwen3moe with attention on the GPU and the experts on the CPU (r11
//! stage 2): the GPU half of `crate::moe::MoeQwen3`.
//!
//! Per layer the GPU runs the attention sub-block (`enqueue_attn` /
//! `attn_half`, the dense kernels unchanged) and the router (`moe_route`:
//! moe.cu `moe_logits`, the FFN norm and a warp per expert's logit, then
//! `moe_router`, the `MoeKind`'s rule and an exact top k; fixed op orders
//! per token, so a token's bits don't depend on its batch). One copy brings the normed
//! states, expert ids and weights to the host; the caller's CPU experts
//! (`Qwen2::moe_layer[_batch]`) make y; one copy takes y back and `moe_add`
//! adds it into the residual stream before the next layer. KV lives on the
//! GPU only.
//!
//! Decode replays a captured graph per segment (layer i's add of y_{i-1},
//! attention and router; the last segment the add and the head), so the
//! round trip per layer is two copies, a sync and one graph launch.
//! Batched passes (verify, prefill) launch kernel by kernel, as the dense
//! batched passes do.
//!
//! Exactness: decode and batched passes share the attention's bits (G3:
//! batched == decode), `moe_route` is per token, and the CPU experts give a
//! token the same bits alone or in a batch: decode == feed_batch == verify,
//! bit for bit.

use super::batch::{BatchIn, Place};
use super::experts::{CudaExperts, ResBufs};
use super::mla::Res;
use super::slots::CudaPool;
use super::*;
use crate::lm::{RowOut, SeqRow, StepError};

/// moe.cu's kernels (`Kernels::moe_module`).
pub(crate) struct MoeFns<'m> {
    logits: Func<'m>,
    route: Func<'m>,
    add: Func<'m>,
}

impl<'m> MoeFns<'m> {
    pub(crate) fn new(module: &'m Module<'m>) -> Result<MoeFns<'m>, String> {
        Ok(MoeFns {
            logits: module.function("moe_logits")?,
            route: module.function("moe_router")?,
            add: module.function("moe_add")?,
        })
    }
}

/// A MoE family on the GPU: its router rule and its pass. Decode and the
/// batched passes dispatch on it in one place (`crate::moe::MoeQwen3`).
pub(crate) enum MoeKind<'m> {
    /// qwen3moe: softmax over every expert, the top k renormalized.
    Qwen3(MoeFns<'m>),
    /// gpt-oss: the biased logits' top k, softmax over those k.
    Oai(MoeFns<'m>),
    /// deepseek2: the MLA layers (`super::mla`), their own pass.
    Mla(Box<super::mla::MlaFns<'m>>),
}

impl<'m> MoeKind<'m> {
    /// `m`'s kind: `router` is `Kernels::moe_module_for(m)`, `dense` the
    /// model's module. An arch without a kind is an Err (a new MoE family
    /// gets its rule here, not qwen3moe's by default).
    pub(crate) fn new(
        m: &crate::gguf::Model,
        router: &'m Module<'m>,
        dense: &'m Module<'m>,
    ) -> Result<MoeKind<'m>, String> {
        Ok(match m.arch.as_str() {
            "deepseek2" => MoeKind::Mla(Box::new(super::mla::MlaFns::new(router, dense)?)),
            "gpt-oss" => MoeKind::Oai(MoeFns::new(router)?),
            "qwen3moe" => MoeKind::Qwen3(MoeFns::new(router)?),
            a => return Err(format!("{a}: no MoE router kind on the GPU")),
        })
    }

    /// The qwen3moe-style pass's kernels (`moe_step`, `moe_tokens`).
    fn fns(&self) -> &MoeFns<'m> {
        match self {
            MoeKind::Qwen3(f) | MoeKind::Oai(f) => f,
            MoeKind::Mla(_) => panic!("an MLA model runs mla_step / mla_tokens"),
        }
    }
}

/// moe.cu `moe_router`'s gates.
pub(crate) const GATE_SOFTMAX: i32 = 0;
pub(crate) const GATE_SIGMOID: i32 = 1;
pub(crate) const GATE_OAI: i32 = 2;

/// Enqueue moe.cu `moe_router` over nb tokens' logits `lg` ([nb][n_e])
/// into ids and w ([nb][k] each): `gate`, the selection `bias` (n_e
/// floats, or null), the renorm and the scale.
///
/// # Safety
/// The buffers hold what they are said to.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_router(
    g: &Gpu,
    f: &Func,
    lg: Arg,
    (n_e, k, nb): (usize, usize, usize),
    gate: i32,
    bias: Arg,
    norm: bool,
    scale: f32,
    (ids, w): (Arg, Arg),
) -> Result<(), String> {
    // SAFETY: moe_router's signature; dynamic shared memory 2 n_e floats.
    unsafe {
        g.launch(
            f,
            (nb as u32, 1, 1),
            (MOE_THREADS, 1, 1),
            (2 * n_e * 4) as u32,
            &[
                lg,
                Arg::I32(n_e as i32),
                Arg::I32(k as i32),
                Arg::I32(gate),
                bias,
                Arg::I32(norm as i32),
                Arg::F32(scale),
                ids,
                w,
            ],
        )
    }
}

/// AXON_MOE_PROFILE's report interval, in decode steps.
const PROFILE_EVERY: f64 = 64.0;

/// One decode step of layer `seg` (of n) into AXON_MOE_PROFILE's sums:
/// its synced GPU segment time, its host round trip's four times (None: a
/// resident layer, no round trip, CPU columns stay 0), and the step. Every
/// MoE layer counts every step, resident or not (counting only in the round
/// trip left resident layers at 0 steps: the report's inf / NaN). True: the
/// last layer has `PROFILE_EVERY` steps, report now.
fn prof_step(p: &mut [Prof], seg: usize, n: usize, gpu_s: f64, cpu: Option<[f64; 4]>) -> bool {
    p[seg][0] += gpu_s;
    if let Some(c) = cpu {
        for (i, v) in c.iter().enumerate() {
            p[seg][1 + i] += v;
        }
    }
    p[seg][5] += 1.0;
    seg + 1 == n && p[seg][5] >= PROFILE_EVERY
}

/// AXON_MOE_PROFILE's report: per layer and the sum.
fn profile_report(p: &[Prof]) {
    for l in profile_lines(p) {
        eprintln!("{l}");
    }
}

/// `profile_report`'s lines: per layer, then the per-step sum. A layer with
/// no step counted is skipped (no 0 / 0); a resident layer counts its steps
/// with its CPU columns 0 (`moe_step`). The launch column is a batched
/// pass's (`moe_ffn`; 0 in decode steps, which replay graphs), and a CPU
/// layer of one also tells the distinct experts it ran per step ("used").
fn profile_lines(p: &[Prof]) -> Vec<String> {
    const NAMES: [&str; 6] = ["gpu", "down", "in", "experts", "up", "launch"];
    const COLS: [usize; 6] = [0, 1, 2, 3, 4, P_LAUNCH];
    let mut sum = [0.0; 6];
    let (mut used, mut cpu_layers) = (0.0, 0);
    let mut out = Vec::new();
    let mut shown = 0;
    for (l, x) in p.iter().enumerate() {
        let n = x[P_STEPS];
        // (moe_step counts every layer: a layer without steps is a bug)
        debug_assert!(n > 0.0, "AXON_MOE_PROFILE: layer {l} has no step");
        if n == 0.0 {
            continue;
        }
        shown += 1;
        let mut cols: Vec<String> = (0..6)
            .map(|i| {
                sum[i] += x[COLS[i]] / n;
                format!("{} {:.1}", NAMES[i], x[COLS[i]] / n * 1e6)
            })
            .collect();
        if x[P_USED] > 0.0 {
            used += x[P_USED] / n;
            cpu_layers += 1;
            cols.push(format!("used {:.1}", x[P_USED] / n));
        }
        out.push(format!(
            "[moe profile] layer {l} (us): {} ({n} steps)",
            cols.join(", ")
        ));
    }
    let mut cols: Vec<String> = (0..6)
        .map(|i| format!("{} {:.3}", NAMES[i], sum[i] * 1e3))
        .collect();
    if cpu_layers > 0 {
        cols.push(format!(
            "experts used {:.1} a CPU layer",
            used / cpu_layers as f64
        ));
    }
    out.push(format!(
        "[moe profile] per step (ms): {}, {shown} layers",
        cols.join(", ")
    ));
    out
}

/// AXON_MOE_PROFILE's report of one batched pass of nb tokens (`moe_tokens`,
/// each layer one step): per layer, the sum, and the pass's wall time with
/// the CPU experts' share of it (the head and the last layer's x += y are
/// in the wall time only).
fn pass_report(p: &[Prof], nb: usize, wall_s: f64) {
    for l in profile_lines(p) {
        eprintln!("{l}");
    }
    eprintln!(
        "{}",
        pass_line(p, &format!("pass of {nb} tokens"), wall_s, 1.0)
    );
}

/// `pass_report`'s summary of `what` (`steps` passes of it, `wall_s` their
/// wall time in all): per pass, the wall time, the GPU segments (synced
/// for the profile) and the host's launching inside them, the round trips
/// and the CPU experts' share of the wall time, the rest (the head after
/// the last layer, the sync after it); then the distinct experts a CPU
/// layer ran a pass (a layer's own passes: a feed of several passes is
/// `steps` 1 but a pass each in its layers), the mean over the CPU layers.
fn pass_line(p: &[Prof], what: &str, wall_s: f64, steps: f64) -> String {
    let sum = |i: usize| p.iter().map(|x| x[i]).sum::<f64>() / steps;
    let wall = wall_s / steps;
    let (gpu, cpu) = (sum(0), sum(1) + sum(2) + sum(3) + sum(4));
    let cpu_layers = p.iter().filter(|x| x[P_USED] > 0.0).count();
    let used = match cpu_layers {
        0 => String::new(),
        n => format!(
            "; experts used {:.1} a CPU layer",
            (p.iter().filter(|x| x[P_USED] > 0.0))
                .map(|x| x[P_USED] / x[P_STEPS])
                .sum::<f64>()
                / n as f64
        ),
    };
    format!(
        "[moe profile] {what} (ms): wall {:.3}, gpu segments {:.3} (launch {:.3}: {:.1} %), \
         round trips {:.3} (experts {:.3}: {:.1} %), rest {:.3}{used}",
        wall * 1e3,
        gpu * 1e3,
        sum(P_LAUNCH) * 1e3,
        100.0 * sum(P_LAUNCH) / wall,
        cpu * 1e3,
        sum(3) * 1e3,
        100.0 * sum(3) / wall,
        (wall - gpu - cpu) * 1e3
    )
}

/// AXON_MOE_PROFILE's seconds per layer: the GPU segment (synced for the
/// profile), the copy down and its wait, the host's unpacking, the CPU
/// experts, y's packing and copy up; then the steps; then a batched pass's
/// (`moe_ffn`) launch time, the host's time from the segment's start (the
/// last layer's experts handed over: after its sync if resident, after its
/// round trip if not) to its sync: issuing that layer's resident experts
/// and x += y, this layer's attention and router (the GPU runs them as they
/// come). The head's issue after the last layer is in a pass's rest, so
/// launch + rest bounds what launching kernel by kernel costs a pass. Last,
/// the distinct experts a CPU layer ran (summed over the steps).
type Prof = [f64; 8];

/// `Prof`'s columns past the four round trip times.
const P_STEPS: usize = 5;
const P_LAUNCH: usize = 6;
const P_USED: usize = 7;

/// The distinct experts among `ids` (`n_e` of them).
fn distinct(ids: &[i32], n_e: usize) -> usize {
    let mut seen = vec![false; n_e];
    ids.iter()
        .filter(|&&e| !std::mem::replace(&mut seen[e as usize], true))
        .count()
}

/// Layer l's resident experts and the cache's scratch for them, if l is
/// resident (`--gpu-experts`).
fn resident<'a, 'g>(res: Res<'a, 'g>, l: usize) -> Option<(&'a CudaExperts<'g>, &'a ResBufs<'g>)> {
    let (r, rb) = res?;
    Some((r.get(l)?, rb))
}

/// moe.cu MOE_THREADS (moe_router) and MOE_LG_WARPS (moe_logits).
pub(super) const MOE_THREADS: u32 = 128;
pub(super) const MOE_LG_WARPS: usize = 8;

/// A cache's MoE scratch: for up to `max` tokens the router's output
/// (normed states [nb][dim] f32, then ids [nb][k] i32, then weights [nb][k]
/// f32, packed for nb), the experts' y [nb][dim], their pinned host twins,
/// and the decode step's graphs.
pub struct MoeBufs<'g> {
    max: usize,
    r: DevBuf<'g>,
    /// The router logits, [max][n_expert] f32.
    lg: DevBuf<'g>,
    y: DevBuf<'g>,
    host_r: HostBuf<'g>,
    host_y: HostBuf<'g>,
    /// Per segment (`n_layers + 1` of them) 4 variants: layers by cmb64,
    /// the last by `Head`.
    graphs: Vec<Option<Graph<'g>>>,
    /// The cache's `graph_gen` when `graphs` were captured: a different
    /// one (a table set, a view moved) drops them before a replay.
    graph_gen: u64,
    /// AXON_MOE_PROFILE=1: decode steps' `Prof` per layer, told on
    /// stderr every `PROFILE_EVERY` steps (the segments synced: slower).
    /// Its presence also turns on `moe_tokens`' report of every batched
    /// pass (`pass_report`), and a pool's (`moe_pool_feed`, `moe_pool_step`).
    prof: Option<Vec<Prof>>,
    /// AXON_MOE_PROFILE: a pool's steps (`moe_pool_step`) by their rows:
    /// the `Prof` per layer and the wall time, summed, told every
    /// `PROFILE_EVERY` steps of that many rows (`pool_step_prof`). Boxed:
    /// the scratch stays small beside `Scratch`'s other variant.
    steps: Box<StepSums>,
}

impl MoeBufs<'_> {
    /// Decode graphs held, and the cache generation they were made for.
    #[cfg(test)]
    pub(crate) fn graphs_held(&self) -> (usize, u64) {
        (self.graphs.iter().flatten().count(), self.graph_gen)
    }

    /// Tests: the pool steps profiled since the last report, by rows: the
    /// steps, then per layer (a step's mean) its distinct experts (0:
    /// resident), launch and GPU segment seconds (`Prof`).
    #[cfg(test)]
    pub(crate) fn profiled_steps(&self) -> Vec<ProfiledSteps> {
        (self.steps.iter())
            .map(|(&rows, (p, _))| {
                let n = p.last().map_or(0.0, |x| x[P_STEPS]);
                let per = |i: usize| p.iter().map(|x| x[i] / n).collect();
                ProfiledSteps {
                    rows,
                    steps: n,
                    used: per(P_USED),
                    launch: per(P_LAUNCH),
                    gpu: per(0),
                }
            })
            .collect()
    }

    /// Tests: AXON_MOE_PROFILE on for this scratch (as if it had been set
    /// when the scratch was made), for `n_layers` layers.
    #[cfg(test)]
    pub(crate) fn profile_on(&mut self, n_layers: usize) {
        self.prof = Some(vec![[0.0; 8]; n_layers]);
    }

    /// AXON_MOE_PROFILE: a pool step of `rows` rows (`step_sum`), its
    /// report on stderr when one is due.
    fn pool_step_prof(&mut self, pp: &[Prof], rows: usize, wall_s: f64) {
        for l in step_sum(&mut self.steps, pp, rows, wall_s) {
            eprintln!("{l}");
        }
    }
}

/// A pool step of `rows` rows (its `Prof` per layer `pp`, `wall_s`) into
/// that many rows' sums in `steps`; at `PROFILE_EVERY` steps their report
/// (per layer, then per step: `profile_lines`, `pass_line`), and they start
/// over. The report's lines (none: not due).
fn step_sum(steps: &mut StepSums, pp: &[Prof], rows: usize, wall_s: f64) -> Vec<String> {
    let (sum, wall) = steps
        .entry(rows)
        .or_insert_with(|| (vec![[0.0; 8]; pp.len()], 0.0));
    for (a, b) in sum.iter_mut().zip(pp) {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    }
    *wall += wall_s;
    let n = sum.last().map_or(0.0, |x| x[P_STEPS]);
    if n < PROFILE_EVERY {
        return Vec::new();
    }
    let what = format!("pool step of {rows} rows, {n} steps,");
    debug_assert!(
        sum.iter().all(|x| x[P_STEPS] == n),
        "{what}: a layer skipped"
    );
    let mut out = profile_lines(sum);
    out.push(pass_line(sum, &what, *wall, n));
    steps.remove(&rows);
    out
}

/// A pool's profiled steps by rows: the `Prof` per layer and the wall
/// time, summed (`step_sum`).
type StepSums = std::collections::BTreeMap<usize, (Vec<Prof>, f64)>;

/// Tests (`MoeBufs::profiled_steps`): the pool steps of `rows` rows
/// profiled since the last report, and per layer a step's mean distinct
/// experts, launch and GPU segment seconds.
#[cfg(test)]
pub(crate) struct ProfiledSteps {
    pub rows: usize,
    pub steps: f64,
    pub used: Vec<f64>,
    pub launch: Vec<f64>,
    pub gpu: Vec<f64>,
}

/// What the CPU experts get per layer: the layer, nb normed states (token
/// major), each token's k expert ids (rank order) and weights; they write
/// y, token major.
pub(crate) type Experts<'a> = dyn FnMut(usize, &[f32], &[i32], &[f32], &mut [f32]) + 'a;

/// `b` (4-byte aligned, a whole number of floats) as floats in place.
fn as_f32(b: &[u8]) -> &[f32] {
    // SAFETY: any 4 bytes are a valid f32.
    let (pre, v, post) = unsafe { b.align_to::<f32>() };
    assert!(pre.is_empty() && post.is_empty(), "f32 alignment");
    v
}

/// `b` (4-byte aligned, a whole number of ints) as i32s in place.
fn as_i32(b: &[u8]) -> &[i32] {
    // SAFETY: any 4 bytes are a valid i32.
    let (pre, v, post) = unsafe { b.align_to::<i32>() };
    assert!(pre.is_empty() && post.is_empty(), "i32 alignment");
    v
}

/// f32s of little-endian bytes.
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect()
}

impl<'g> CudaQwen2<'g> {
    fn moe_k(&self) -> (usize, usize) {
        let d = self.moe.expect("a mixture-of-experts model");
        (d.n_expert, d.k)
    }

    /// Scratch for passes of up to `max` tokens (the cache's batch max).
    pub(crate) fn moe_bufs(&self, max: usize) -> Result<MoeBufs<'g>, String> {
        let (n_e, _) = self.moe_k();
        let (rb, yb) = self.moe_bufs_rb_yb(max);
        let g = self.gpu;
        Ok(MoeBufs {
            max,
            r: g.alloc(rb)?,
            lg: g.alloc(max * n_e * 4)?,
            y: g.alloc(yb)?,
            host_r: g.host_alloc(rb)?,
            host_y: g.host_alloc(yb)?,
            graphs: (0..(self.n_layers + 1) * 4).map(|_| None).collect(),
            graph_gen: 0,
            prof: std::env::var("AXON_MOE_PROFILE")
                .is_ok_and(|v| v == "1")
                .then(|| vec![[0.0; 8]; self.n_layers]),
            steps: Box::default(),
        })
    }

    /// `moe_bufs(max)`'s exchange buffers' bytes: (r, y), each also
    /// host-pinned.
    fn moe_bufs_rb_yb(&self, max: usize) -> (usize, usize) {
        let (_, k) = self.moe_k();
        (max * (self.dim + 2 * k) * 4, max * self.dim * 4)
    }

    /// The device bytes of a serving pool's MoE scratch for slots of up to
    /// `ctx` positions (beside the GPU half's, `serve_paged_bytes`): the
    /// pool's `moe_bufs` for its passes (the batch scratch's tokens,
    /// `batch_for(ctx)`) and its slot view's one-token ones, and with `res`
    /// (the resident experts' dim, ffn, k) both sizes' `ResBufs`.
    pub(crate) fn moe_pool_scratch_bytes(
        &self,
        ctx: usize,
        res: Option<(usize, usize, usize)>,
    ) -> usize {
        let (n_e, _) = self.moe_k();
        let bufs = |max: usize| {
            let (rb, yb) = self.moe_bufs_rb_yb(max);
            rb + yb + max * n_e * 4
        };
        let resb = |max: usize| res.map_or(0, |(d, f, k)| ResBufs::bytes(max, d, f, k));
        let max = self.batch_for(ctx);
        bufs(max) + bufs(1) + resb(max) + resb(1)
    }

    /// The router's outputs for nb tokens in `mb.r`: (h, ids, w) args.
    fn route_args(&self, mb: &MoeBufs, nb: usize) -> (Arg, Arg, Arg) {
        let (_, k) = self.moe_k();
        let hb = nb * self.dim * 4;
        (mb.r.arg(), mb.r.arg_at(hb), mb.r.arg_at(hb + nb * k * 4))
    }

    /// Enqueue the router of layer li over nb states at x into `mb.r`:
    /// moe.cu `moe_logits` (the FFN norm and the logits) then `moe_router`
    /// with `kind`'s rule.
    ///
    /// # Safety
    /// x holds nb rows of dim floats; nb <= mb.max.
    unsafe fn moe_route(
        &self,
        kind: &MoeKind,
        mb: &MoeBufs,
        li: usize,
        x: Arg,
        nb: usize,
    ) -> Result<(), String> {
        let (n_e, k) = self.moe_k();
        let l = &self.layers[li];
        let Ffn::Moe { router } = l.ffn else {
            panic!("layer {li} is not a mixture-of-experts layer")
        };
        assert!(nb <= mb.max);
        let (h, ids, w) = self.route_args(mb, nb);
        let mf = kind.fns();
        // The kind and the layer's gpt-oss weights agree (both from the
        // arch): a Qwen3 kind over gpt-oss layers would drop the bias.
        debug_assert_eq!(l.oss.is_some(), matches!(kind, MoeKind::Oai(_)));
        let (gate, bias, norm) = match kind {
            MoeKind::Oai(_) => {
                let o = l.oss.expect("a gpt-oss layer");
                (GATE_OAI, self.vecs.arg_at(o.router_b * 4), false)
            }
            _ => (GATE_SOFTMAX, Arg::Ptr(0), true),
        };
        // SAFETY: the kernels' signatures; the router is [n_e][dim] floats
        // at `router` in vecs, the norm dim floats at ffn_norm, gpt-oss's
        // router bias n_e at router_b; mb.r holds nb tokens' h, ids and w
        // (route_args), mb.lg nb rows of n_e logits; dynamic shared memory
        // dim floats (moe_logits).
        unsafe {
            self.gpu.launch(
                &mf.logits,
                (n_e.div_ceil(MOE_LG_WARPS) as u32, nb as u32, 1),
                ((MOE_LG_WARPS * 32) as u32, 1, 1),
                (self.dim * 4) as u32,
                &[
                    x,
                    self.vecs.arg_at(l.ffn_norm * 4),
                    Arg::F32(self.eps),
                    Arg::I32(self.dim as i32),
                    self.vecs.arg_at(router * 4),
                    Arg::I32(n_e as i32),
                    h,
                    mb.lg.arg(),
                ],
            )?;
            launch_router(
                self.gpu,
                &mf.route,
                mb.lg.arg(),
                (n_e, k, nb),
                gate,
                bias,
                norm,
                1.0,
                (ids, w),
            )
        }
    }

    /// Enqueue x += mb.y for nb tokens.
    ///
    /// # Safety
    /// x holds nb rows of dim floats; nb <= mb.max.
    unsafe fn moe_add(&self, mf: &MoeFns, mb: &MoeBufs, x: Arg, nb: usize) -> Result<(), String> {
        assert!(nb <= mb.max);
        let n = nb * self.dim;
        // SAFETY: moe_add's signature; both hold n floats.
        unsafe {
            self.gpu.launch(
                &mf.add,
                (n.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &[x, mb.y.arg(), Arg::I32(n as i32)],
            )
        }
    }

    /// Enqueue a resident layer's routed experts over nb tokens: the
    /// router's normed states, ids and weights in mb.r (what the round trip
    /// copies down) to mb.y (what it copies up), on the GPU. The twins: the
    /// CPU experts' bits (`cuda::qwen2::experts`).
    ///
    /// # Safety
    /// mb.r holds layer's router output for nb <= mb.max tokens; rb is the
    /// cache's scratch for at least nb.
    unsafe fn moe_resident(
        &self,
        mb: &MoeBufs,
        ex: &CudaExperts<'g>,
        rb: &ResBufs<'g>,
        nb: usize,
    ) -> Result<(), String> {
        let (h, ids, w) = self.route_args(mb, nb);
        // SAFETY: the caller's.
        unsafe { ex.enqueue(rb, h, ids, w, nb, mb.y.arg()) }
    }

    /// The host round trip of layer li after its `moe_route` (enqueued):
    /// the router's output down, the CPU experts, y up (enqueued, ordered
    /// before what comes next on the stream). Its four times, and with
    /// `count` (AXON_MOE_PROFILE) the distinct experts the nb tokens use.
    fn moe_round_trip(
        &self,
        mb: &mut MoeBufs<'g>,
        li: usize,
        nb: usize,
        experts: &mut Experts,
        count: bool,
    ) -> Result<([f64; 4], usize), String> {
        let (_, k) = self.moe_k();
        let dim = self.dim;
        let n = nb * (dim + 2 * k) * 4;
        let t0 = std::time::Instant::now();
        mb.host_r.copy_from(&mb.r, 0, n)?;
        let b = &mb.host_r.bytes_mut()?[..n]; // waits for the layer and copy
        let t1 = std::time::Instant::now();
        // The pinned buffers are page-aligned: read and write them as
        // floats (and ints) in place.
        let (hb, rest) = b.split_at(nb * dim * 4);
        let (ib, wb) = rest.split_at(nb * k * 4);
        let (h, ids, w) = (as_f32(hb), as_i32(ib), as_f32(wb));
        let used = match count {
            true => distinct(ids, self.moe_k().0),
            false => 0,
        };
        // SAFETY: host_r's wait above synced the stream, after host_y's
        // last copy (the previous layer's y): no second wait for it.
        unsafe { mb.host_y.assume_synced() };
        let yb = &mut mb.host_y.bytes_mut()?[..nb * dim * 4];
        // SAFETY: any bytes are a valid f32; the prefix is empty (asserted).
        let (pre, y, _) = unsafe { yb.align_to_mut::<f32>() };
        assert!(pre.is_empty(), "pinned buffer alignment");
        let t2 = std::time::Instant::now();
        experts(self.first + li, h, ids, w, y);
        let t3 = std::time::Instant::now();
        mb.host_y.copy_to(&mb.y, 0, nb * dim * 4)?;
        let t4 = std::time::Instant::now();
        // AXON_MOE_PROFILE's CPU columns: the caller (`moe_step`, a decode
        // step, or `moe_ffn` profiled) adds them with the step (`prof_step`).
        let t = [t1 - t0, t2 - t1, t3 - t2, t4 - t3].map(|d| d.as_secs_f64());
        Ok((t, used))
    }

    /// One decode step of `token` at `pos` (logits and the argmax into the
    /// cache; `head` must be `Head::Argmax`), the experts by `experts`, or on
    /// the GPU for the layers resident in `res`. Waits for every CPU-expert
    /// layer's router; the head is enqueued, not waited for.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_step(
        &self,
        kind: &MoeKind,
        c: &mut CudaCache<'g>,
        mb: &mut MoeBufs<'g>,
        token: u32,
        pos: usize,
        head: Head,
        experts: &mut Experts,
        res: Res<'_, 'g>,
    ) -> Result<(), String> {
        assert_eq!(c.net, self.id, "a CudaCache used with another CudaQwen2");
        // Head::No would only add the last layer's FFN into x, which the
        // next step's embedding overwrites: no caller wants it.
        assert!(head == Head::Argmax, "moe_step: {head:?}");
        assert!(
            pos < c.max_ctx,
            "position {pos} exceeds cache size {}",
            c.max_ctx
        );
        c.debug_covers(0, pos + 1);
        assert!((token as usize) < self.vocab, "token {token} out of range");
        let p = c.host_params.bytes_mut()?;
        p[0..4].copy_from_slice(&token.to_le_bytes());
        p[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
        c.host_params.copy_to(&c.params, 0, 8)?;
        let cmb64 = cmb64_at(pos);
        let n = self.layers.len();
        let mf = kind.fns();
        if mb.graph_gen != c.graph_gen {
            mb.graphs.iter_mut().for_each(|g| *g = None);
            mb.graph_gen = c.graph_gen;
        }
        for seg in 0..=n {
            let c = &*c;
            let run = |mb: &MoeBufs| -> Result<(), String> {
                let params = c.params.arg();
                let on = &mut |_: &'static str, _: usize| Ok(());
                // SAFETY: x holds dim floats, mb one token's scratch.
                unsafe {
                    if seg == 0 {
                        self.enqueue_input(c, params, on)?;
                    } else if resident(res, self.first + seg - 1).is_none() {
                        // (a resident layer added its y into x itself)
                        self.moe_add(mf, mb, c.x.arg(), 1)?;
                    }
                    if seg < n {
                        self.enqueue_attn(c, seg, params, cmb64, on)?;
                        self.moe_route(kind, mb, seg, c.x.arg(), 1)?;
                        // A resident layer's experts in the same graph: they
                        // read mb.r and add their y into x (moe_sum_add:
                        // moe_sum's then moe_add's ops, in order), where the
                        // round trip's y would be added by the next segment's
                        // moe_add. Nothing reads x in between.
                        if let Some((ex, rb)) = resident(res, self.first + seg) {
                            let (h, ids, w) = self.route_args(mb, 1);
                            ex.enqueue_add(rb, h, ids, w, c.x.arg())?;
                        }
                    } else {
                        self.enqueue_head(c, head, on)?;
                    }
                }
                Ok(())
            };
            let ts = std::time::Instant::now();
            let v = seg * 4
                + if seg < n {
                    cmb64 as usize
                } else {
                    head as usize
                };
            if self.graphs {
                if mb.graphs[v].is_none() {
                    let g = self.gpu.capture(|| run(mb))?;
                    mb.graphs[v] = Some(g);
                }
                // SAFETY: the graph's buffers are the cache's, the scratch's
                // and the model's, all borrowed for this call; the scratch
                // owns the graph and lives with the cache.
                unsafe { mb.graphs[v].as_ref().unwrap().launch()? };
            } else {
                run(mb)?;
            }
            if seg < n {
                let gpu_s = match mb.prof.is_some() {
                    true => {
                        self.gpu.sync()?;
                        ts.elapsed().as_secs_f64()
                    }
                    false => 0.0,
                };
                let cpu = match resident(res, self.first + seg) {
                    None => Some(self.moe_round_trip(mb, seg, 1, experts, false)?.0),
                    Some(_) => None,
                };
                if let Some(p) = &mut mb.prof
                    && prof_step(p, seg, n, gpu_s, cpu)
                {
                    profile_report(p);
                    p.iter_mut().for_each(|x| *x = [0.0; 8]);
                }
            }
        }
        Ok(())
    }

    /// The logits after `moe_step` with `Head::Argmax`.
    pub(crate) fn moe_logits(&self, c: &mut CudaCache<'g>) -> Result<Vec<f32>, String> {
        let n = self.vocab * 4;
        c.host_out.copy_from(&c.logits, 0, n)?;
        Ok(f32s(&c.host_out.bytes_mut()?[..n]))
    }

    /// The greedy pick after `moe_step` with `Head::Argmax`.
    pub(crate) fn moe_pick(&self, c: &mut CudaCache<'g>) -> Result<u32, String> {
        c.host_out.copy_from(&c.best, 0, 4)?;
        let b = &c.host_out.bytes_mut()?[..4];
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A batched pass's MoE FFN (`pass_hooked`'s hook): per MoE layer li
    /// over the pass's n rows at x, the router into `mb.r`, the experts
    /// (resident in `res`: on the GPU, enqueued; else the host round trip
    /// by `experts`), then x += y. Every op is per token (module docs), so
    /// a row's bits don't depend on what else is in the pass: one
    /// sequence's tokens (`moe_tokens`, `moe_pool_feed`) or rows of many
    /// (`moe_pool_step`). `prof`: AXON_MOE_PROFILE's `Prof` per layer, one
    /// step each (the GPU synced before each layer's experts; unprofiled,
    /// not a clock read). A pass whose layers are all resident and
    /// unprofiled only enqueues: capturable.
    fn moe_ffn<'s>(
        &'s self,
        kind: &'s MoeKind,
        mb: &'s mut MoeBufs<'g>,
        experts: &'s mut Experts,
        res: Res<'s, 'g>,
        mut prof: Option<&'s mut Vec<Prof>>,
    ) -> impl FnMut(usize, Arg, usize) -> Result<(), String> + 's {
        let n_layers = self.layers.len();
        // Profiled: the current GPU segment's start (`Prof`'s launch).
        let mut mark = prof.is_some().then(std::time::Instant::now);
        move |li: usize, x: Arg, n: usize| -> Result<(), String> {
            // SAFETY: x holds the pass's n <= mb.max rows (moe_route
            // asserts n <= mb.max).
            unsafe { self.moe_route(kind, mb, li, x, n)? };
            // Profiled: the GPU's work since the last layer's experts were
            // handed over (its resident experts if any, its x += y; this
            // layer's attention and router; the embedding too in layer 0),
            // and the host's share of it, the issuing up to here (`Prof`).
            let (gpu_s, launch_s) = match mark {
                Some(m) => {
                    let launch_s = m.elapsed().as_secs_f64();
                    self.gpu.sync()?;
                    (m.elapsed().as_secs_f64(), launch_s)
                }
                None => (0.0, 0.0),
            };
            let (cpu, used) = match resident(res, self.first + li) {
                // SAFETY: mb.r holds layer li's router output for n rows; rb
                // is the scratch made with mb (its max is mb.max's).
                Some((ex, rb)) => {
                    // (profiled: issuing them is the next segment's launch)
                    mark = mark.map(|_| std::time::Instant::now());
                    unsafe { self.moe_resident(mb, ex, rb, n)? };
                    (None, 0)
                }
                None => {
                    let (t, used) = self.moe_round_trip(mb, li, n, experts, mark.is_some())?;
                    mark = mark.map(|_| std::time::Instant::now());
                    (Some(t), used)
                }
            };
            if let Some(pp) = prof.as_deref_mut() {
                prof_step(pp, li, n_layers, gpu_s, cpu);
                pp[li][P_LAUNCH] += launch_s;
                pp[li][P_USED] += used as f64;
            }
            // SAFETY: as above.
            unsafe { self.moe_add(kind.fns(), mb, x, n)? };
            Ok(())
        }
    }

    /// Whether every MoE layer's experts are resident in `res` (then a
    /// batched pass only enqueues: a pool step may run as a graph).
    fn all_resident(&self, res: Res<'_, 'g>) -> bool {
        (self.layers.iter().enumerate()).all(|(li, l)| {
            !matches!(l.ffn, Ffn::Moe { .. }) || resident(res, self.first + li).is_some()
        })
    }

    /// The MoE pool's `feed_slot` (`crate::moe::MoePool`): `tokens` at
    /// start.. into slot `slot` of `p`, in passes of up to `p.pass_max()`
    /// tokens (`feed_slot`'s checks and pages), each MoE layer's FFN by
    /// `moe_ffn` on `mb`, the pool's scratch (made for `p.pass_max()`).
    /// Kernel by kernel, as `moe_tokens`; waits for the passes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_pool_feed(
        &self,
        kind: &MoeKind,
        p: &mut CudaPool<'g>,
        mb: &mut MoeBufs<'g>,
        slot: usize,
        tokens: &[u32],
        start: usize,
        experts: &mut Experts,
        res: Res<'_, 'g>,
    ) -> Result<(), String> {
        if mb.max < p.pass_max() {
            return Err(format!(
                "moe_pool_feed: scratch for {} tokens, passes of {}",
                mb.max,
                p.pass_max()
            ));
        }
        // AXON_MOE_PROFILE: the feed's `Prof` per layer (a step per pass),
        // the GPU segments synced (slower), told after it (`pass_report`).
        let prof = mb.prof.is_some();
        let mut pp = vec![[0.0; 8]; if prof { self.layers.len() } else { 0 }];
        let t = prof.then(std::time::Instant::now);
        {
            let mut ffn = self.moe_ffn(kind, mb, experts, res, prof.then_some(&mut pp));
            self.feed_slot_hooked(p, slot, tokens, start, Some(&mut ffn))?;
        }
        if let Some(t) = t {
            self.gpu.sync()?;
            let what = format!("pool feed of {} tokens", tokens.len());
            for l in profile_lines(&pp) {
                eprintln!("{l}");
            }
            eprintln!("{}", pass_line(&pp, &what, t.elapsed().as_secs_f64(), 1.0));
        }
        Ok(())
    }

    /// The MoE pool's `step` (`crate::moe::MoePool`): `step_rows` with each
    /// MoE layer's FFN by `moe_ffn` on `mb`, the pool's scratch. A step whose
    /// MoE layers are all resident (and unprofiled) runs through the pool's
    /// step graphs, as a dense pool's; any CPU layer (its round trip waits
    /// on the stream), kernel by kernel. Neither changes a bit.
    pub(crate) fn moe_pool_step(
        &self,
        kind: &MoeKind,
        p: &mut CudaPool<'g>,
        mb: &mut MoeBufs<'g>,
        rows: &[SeqRow],
        experts: &mut Experts,
        res: Res<'_, 'g>,
    ) -> Result<Vec<RowOut>, StepError> {
        if mb.max < rows.len() {
            return Err(StepError::Input(format!(
                "{} rows: the MoE scratch takes {}",
                rows.len(),
                mb.max
            )));
        }
        // AXON_MOE_PROFILE: the step's `Prof` per layer, the GPU segments
        // synced (slower, and never a graph), summed by rows and told every
        // PROFILE_EVERY steps (`pool_step_prof`).
        let prof = mb.prof.is_some();
        let capture = self.all_resident(res) && !prof;
        let mut pp = vec![[0.0; 8]; if prof { self.layers.len() } else { 0 }];
        let t = prof.then(std::time::Instant::now);
        let out = {
            let mut ffn = self.moe_ffn(kind, mb, experts, res, prof.then_some(&mut pp));
            self.step_rows_hooked(p, rows, Some(&mut ffn), capture)?
        };
        if let Some(t) = t {
            // (step_rows_hooked read the picks back: the GPU is done)
            mb.pool_step_prof(&pp, rows.len(), t.elapsed().as_secs_f64());
        }
        Ok(out)
    }

    /// `feed_batch` (head None), `verify_argmax` (Argmax: the picks) or
    /// `prefill_logits` (Last: the logits) of `tokens` at start.., in
    /// passes of up to the cache's batch max; the layers resident in `res`
    /// run their experts on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_tokens(
        &self,
        kind: &MoeKind,
        c: &mut CudaCache<'g>,
        mb: &mut MoeBufs<'g>,
        tokens: &[u32],
        start: usize,
        head: Head,
        experts: &mut Experts,
        res: Res<'_, 'g>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.check_batch(tokens, start, c);
        // A pool's slot view runs its batched passes on the pool's scratch
        // (`BatchLm::lend_scratch`): without it, an Err rather than a panic.
        let Some(b) = c.b.as_ref() else {
            return Err("a batched pass on a slot view: lend_scratch first".into());
        };
        let max = b.max.min(mb.max);
        let ps = match head {
            Head::No | Head::Last => self.prompt_passes(c, tokens.len(), start),
            _ => batch::passes(tokens.len(), max),
        }
        .into_iter()
        .flat_map(|r| {
            batch::passes(r.len(), max)
                .into_iter()
                .map(move |q| r.start + q.start..r.start + q.end)
        })
        .collect::<Vec<_>>();
        let mut picks = Vec::new();
        let prof = mb.prof.is_some();
        let n_layers = self.layers.len();
        for (i, r) in ps.iter().enumerate() {
            let h = match head {
                Head::Last if i + 1 < ps.len() => Head::No,
                h => h,
            };
            let nb = r.len();
            assert!(nb <= mb.max);
            // AXON_MOE_PROFILE: this pass's `Prof` per layer (one step
            // each), the GPU segments synced (slower), told after the pass.
            let mut pp = vec![[0.0; 8]; if prof { n_layers } else { 0 }];
            let t_pass = std::time::Instant::now();
            {
                let mut ffn = self.moe_ffn(kind, mb, experts, res, prof.then_some(&mut pp));
                let input = BatchIn::Tokens(&tokens[r.clone()]);
                let place = Place::Seq {
                    start: start + r.start,
                    base: 0,
                };
                let on = &mut |_: &'static str| Ok(());
                self.pass_hooked(c, input, place, h, None, 0, on, Some(&mut ffn))?;
            }
            if prof {
                self.gpu.sync()?;
                pass_report(&pp, nb, t_pass.elapsed().as_secs_f64());
            }
            if h == Head::Argmax {
                picks.extend(c.b.as_mut().unwrap().picks(nb)?);
            }
        }
        let logits = match head {
            Head::Last => {
                let n = self.vocab * 4;
                let b = c.b.as_ref().unwrap();
                c.host_out.copy_from(&b.logits, 0, n)?;
                f32s(&c.host_out.bytes_mut()?[..n])
            }
            _ => {
                self.gpu.sync()?;
                Vec::new()
            }
        };
        Ok((picks, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::Kernels;

    /// AXON_MOE_PROFILE's step counting (`prof_step`, what `moe_step` runs
    /// per MoE layer and step): resident-only, offloaded-only and mixed
    /// placements over PROFILE_EVERY decode steps of 3 layers. Every layer
    /// counts every step (the bug: resident layers counted none, so the report
    /// divided by 0), the report fires once, on the last layer's last step,
    /// and its lines are finite with the CPU columns of resident layers 0.
    #[test]
    fn moe_profile_counts_every_layer() {
        let steps = PROFILE_EVERY as usize;
        let cpu = Some([1e-5, 2e-5, 3e-4, 1e-5]);
        for (what, resident) in [
            ("resident only", [true, true, true]),
            ("offloaded only", [false, false, false]),
            ("mixed", [false, true, false]),
        ] {
            let mut p: Vec<Prof> = vec![[0.0; 8]; 3];
            let mut fired = Vec::new();
            for step in 0..steps {
                for (seg, &res) in resident.iter().enumerate() {
                    let c = if res { None } else { cpu };
                    if prof_step(&mut p, seg, 3, 1e-4, c) {
                        fired.push((step, seg));
                    }
                }
            }
            assert_eq!(
                fired,
                vec![(steps - 1, 2)],
                "{what}: fires once, on the last step"
            );
            for (seg, x) in p.iter().enumerate() {
                assert_eq!(x[5], PROFILE_EVERY, "{what}: layer {seg} counts every step");
                let cpu_sum: f64 = x[1..5].iter().sum();
                assert_eq!(
                    cpu_sum == 0.0,
                    resident[seg],
                    "{what}: layer {seg} CPU columns"
                );
            }
            let l = profile_lines(&p);
            assert_eq!(l.len(), 4, "{what}: {l:?}");
            assert!(
                l.iter().all(|x| !x.contains("NaN") && !x.contains("inf")),
                "{what}: {l:?}"
            );
            assert!(
                l[3].contains("gpu 0.300") && l[3].ends_with(", 3 layers"),
                "{what}: {l:?}"
            );
        }
    }

    /// `profile_lines`' arithmetic: per-layer means and the per-step sum.
    #[test]
    fn moe_profile_lines_sum() {
        let p: Vec<Prof> = vec![
            [2e-4, 1e-5, 0.0, 3e-4, 1e-5, 2.0, 4e-5, 10.0],
            [1e-4, 0.0, 0.0, 0.0, 0.0, 1.0, 1e-5, 0.0],
        ];
        let l = profile_lines(&p);
        assert_eq!(l.len(), 3, "{l:?}");
        assert!(
            l[1].starts_with("[moe profile] layer 1 (us): gpu 100.0, down 0.0"),
            "{l:?}"
        );
        // Layer 0 is a CPU layer: 10 experts over 2 steps; layer 1 resident.
        assert!(l[0].contains("launch 20.0, used 5.0 (2 steps)"), "{l:?}");
        assert!(!l[1].contains("used"), "{l:?}");
        // gpu 2e-4/2 + 1e-4 = 0.2 ms; experts 3e-4/2 = 0.15 ms; launch
        // 4e-5/2 + 1e-5 = 0.03 ms.
        assert!(
            l[2].contains("gpu 0.200")
                && l[2].contains("experts 0.150")
                && l[2].contains("launch 0.030, experts used 5.0 a CPU layer, 2 layers"),
            "{l:?}"
        );
    }

    /// `pass_line`'s arithmetic, per pass over `steps`: the wall time, the
    /// GPU segments and their launches' share, the round trips and the CPU
    /// experts' share, the rest, the distinct experts a CPU layer ran.
    #[test]
    fn moe_pass_line_sums() {
        // 2 steps of 2 layers (the second resident): 10 ms of wall.
        let p: Vec<Prof> = vec![
            [2e-3, 1e-4, 1e-4, 4e-3, 2e-4, 2.0, 1e-3, 12.0],
            [1e-3, 0.0, 0.0, 0.0, 0.0, 2.0, 4e-4, 0.0],
        ];
        let l = pass_line(&p, "pool step of 3 rows, 2 steps,", 10e-3, 2.0);
        assert_eq!(
            l,
            "[moe profile] pool step of 3 rows, 2 steps, (ms): wall 5.000, gpu segments 1.500 \
             (launch 0.700: 14.0 %), round trips 2.200 (experts 2.000: 40.0 %), rest 1.300; \
             experts used 6.0 a CPU layer"
        );
        // No CPU layer: no experts used.
        let r = [p[1]];
        assert!(pass_line(&r, "x", 2e-3, 2.0).ends_with("rest 0.500"));
    }

    /// `step_sum`: steps summed by their rows, each count reported at
    /// PROFILE_EVERY steps (per step: the sums over the steps) and then
    /// started over; another count's sums untouched.
    #[test]
    fn moe_step_sum_by_rows() {
        let mut s = StepSums::new();
        // A CPU layer (3 experts a step) and a resident one; 1 ms a step.
        let pp: Vec<Prof> = vec![
            [1e-4, 0.0, 0.0, 5e-4, 0.0, 1.0, 5e-5, 3.0],
            [2e-4, 0.0, 0.0, 0.0, 0.0, 1.0, 5e-5, 0.0],
        ];
        let every = PROFILE_EVERY as usize;
        for i in 0..every - 1 {
            assert!(step_sum(&mut s, &pp, 2, 1e-3).is_empty(), "step {i}");
            assert!(step_sum(&mut s, &pp, 4, 2e-3).is_empty(), "step {i}");
        }
        let l = step_sum(&mut s, &pp, 2, 1e-3);
        assert_eq!(l.len(), 4, "{l:?}");
        assert!(
            l[3].starts_with(&format!(
                "[moe profile] pool step of 2 rows, {every} steps, (ms): wall 1.000, gpu segments \
                 0.300 (launch 0.100: 10.0 %), round trips 0.500 (experts 0.500: 50.0 %)"
            )) && l[3].ends_with("experts used 3.0 a CPU layer"),
            "{l:?}"
        );
        assert!(!s.contains_key(&2), "2 rows start over");
        assert_eq!(s[&4].0[0][P_STEPS], (every - 1) as f64, "4 rows untouched");
        assert_eq!(step_sum(&mut s, &pp, 4, 2e-3).len(), 4);
        assert!(s.is_empty());
    }

    /// `distinct`: each expert once, whatever the order or repeats.
    #[test]
    fn moe_distinct_experts() {
        assert_eq!(distinct(&[], 4), 0);
        assert_eq!(distinct(&[3, 1, 3, 0, 1, 3], 4), 3);
        assert_eq!(distinct(&[0, 1, 2, 3], 4), 4);
    }

    /// A dense batched pass (`pass_at`: no MoE hook, as a branch that
    /// forgets `moe_tokens` would call it) on a MoE model is an Err, not
    /// `LayerW::dense`'s panic.
    #[test]
    fn moe_gpu_dense_pass_is_an_err() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::moe_model(true) else {
            return;
        };
        let km = Kernels::module_for(&g, &m).unwrap();
        let net = CudaQwen2::with_kv_moe(&g, &km, &m, 256, CacheKv::F16, false, false).unwrap();
        let mut c = net.try_cache(256).unwrap();
        let tokens = [1u32, 2, 3];
        let e = net.pass_with(
            &mut c,
            BatchIn::Tokens(&tokens),
            0,
            Head::Argmax,
            0,
            &mut |_| Ok(()),
        );
        assert!(e.is_err_and(|e| e.contains("mixture-of-experts")));
    }

    /// The dense decode step (`step`, `profile`) on a MoE model is an Err
    /// before anything is written or captured: with graphs on, the stream
    /// is not left in capture mode, so a `moe_step` after it runs.
    #[test]
    fn moe_gpu_dense_step_is_an_err() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let Some(m) = crate::testutil::moe_model(true) else {
            return;
        };
        let km = Kernels::module_for(&g, &m).unwrap();
        let mm = Kernels::moe_module(&g).unwrap();
        let mut net = CudaQwen2::with_kv_moe(&g, &km, &m, 256, CacheKv::F16, false, false).unwrap();
        net.graphs = true;
        let mut c = net.try_cache(256).unwrap();
        let moe_err = |r: Result<(), String>| r.is_err_and(|e| e.contains("mixture-of-experts"));
        assert!(moe_err(net.step(&mut c, Input::Token(1), 0, true)));
        assert!(moe_err(net.profile(&mut c, 1, 0).map(|_| ())));
        let kind = MoeKind::new(&m, &mm, &km).unwrap();
        let mut mb = net.moe_bufs(CudaQwen2::batch_max(&c)).unwrap();
        // Zero experts: only the stream's health is under test.
        let mut ex = |_: usize, _: &[f32], _: &[i32], _: &[f32], y: &mut [f32]| y.fill(0.0);
        net.moe_step(&kind, &mut c, &mut mb, 1, 0, Head::Argmax, &mut ex, None)
            .unwrap();
        assert!((net.moe_pick(&mut c).unwrap() as usize) < net.vocab);
    }
}
