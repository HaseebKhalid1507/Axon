//! The MoE slot pool (`MoeQwen3`'s `BatchLm`, specs/m3a-moe-pool-design.md
//! PR A): qwen3moe and gpt-oss in `axon serve`'s pool. A step is the dense
//! pool's batched pass at `Place::Rows` with each MoE layer's FFN hooked in
//! (`moe_pool_step`), so the contract is the dense pool's: every row's
//! results, tokens and KV bytes are its sequence's alone (`feed_batch`,
//! `forward_argmax`, `forward_cands` on a fresh cache), whatever else is in
//! the step, in any order, in any slot, on any pages, and at any placement
//! of the experts (all on the CPU, mixed, all resident). On the gpt-oss
//! fixture (3 layers: local, global, local; window 4), its top-3 twin (a
//! row's expert sum of 3 terms: its order shows) and the qwen3moe fixture
//! always, the real test models where they are (the pruned
//! Qwen3-30B-A3B: the 30B's shapes; Qwen3-MOE-4x0.6B; gpt-oss-20b: window
//! 128, prompts past it and past 3 pages):
//! - `moe_pool_steps_match_solo_in_any_order` (+ `_models`): the dense
//!   pool's checkpoints 2 and 3 (`slots.rs`), every placement against one
//!   reference (the requests alone, experts on the CPU);
//! - `moe_pool_one_row_step`: a 1-row step's logits == `forward`'s (the
//!   resident layers' `enqueue(1)` + `moe_add` against decode's
//!   `enqueue_add`; `moe_layer` either way on a CPU layer);
//! - `moe_pool_feed_matches_feed_batch`: `feed_slot` in odd chunks into
//!   shuffled pages == `feed_batch`'s KV and next logits;
//! - `moe_pool_release_refeed` (+ `_models`): preemption's backend half,
//!   out of pages, the RAM tier's page copies (qwen3moe: q8 too);
//! - `moe_pool_view_matches_cache`: the single-request path in a slot (a
//!   view on the pool's lent scratch) == a plain cache;
//! - `moe_pool_graphs`: all resident: captured steps, the same bits as
//!   kernel by kernel; any CPU layer or the profile: none; a view's
//!   passes on the lent scratch between captured steps and their replays;
//! - `moe_pool_wide_step`: 64 and 160 rows a step (experts' tiles of many
//!   sequences, the head's slices, masked rows);
//! - `moe_pool_backend`: `BatchLm for Backend`'s MoE arms (serve's calls),
//!   the RAM tier's page copies through them;
//! - `moe_pool_deepseek2_refused`: deepseek2 has no pool (M9b).

use super::oss_tests::GPU_OSS;
use super::*;
use crate::constrain::TokenMask;
use crate::cuda::Kernels;
use crate::cuda::qwen2::experts::GpuExperts;
use crate::cuda::qwen2::twin_gemm_ok;
use crate::kv::KvType;
use crate::lm::{RowHead, SeqRow};
use crate::model::gptoss_tests::{OssDims, oss_fixture_dims};
use crate::sample::{ALL, Cand, CandSpec, SampleArgs, Sampler};

/// A model under test, loaded afresh for each net (residency releases the
/// resident layers' host bytes).
#[derive(Clone, Copy)]
struct Src {
    name: &'static str,
    load: fn() -> Option<Model>,
    /// qwen3moe: resident layers need the r8 twins (sm_80+), and the q8
    /// cache runs too.
    q3: bool,
    /// A real model: placements none / half / auto (fixtures: none / one /
    /// all).
    real: bool,
}

fn oss_fx() -> Option<Model> {
    Some(oss_fixture_dims(GPU_OSS, |_| {}, |_| {}))
}

/// The gpt-oss fixture with 3 experts a token of its 4: a row's weighted
/// sum has 3 terms, so its order shows in the bits (top-2's `w0 d0 + w1 d1`
/// is the same either way round).
const GPU_OSS_K3: OssDims = (3, 256, 16, 2, 64, 64, 4, 3, 64, 4);

fn oss_fx_k3() -> Option<Model> {
    Some(oss_fixture_dims(GPU_OSS_K3, |_| {}, |_| {}))
}

fn q3_fx() -> Option<Model> {
    Some(crate::model::tests::dense_fixture("qwen3moe", crate::quant::Q8_0).0)
}

fn q3_pruned() -> Option<Model> {
    crate::testutil::moe_model(false)
}

fn q3_small() -> Option<Model> {
    crate::testutil::moe_model(true)
}

/// (The top-3 one last: a wrong order of a row's expert sum fails there
/// alone.)
const FIXTURES: [Src; 3] = [
    Src {
        name: "gpt-oss fixture",
        load: oss_fx,
        q3: false,
        real: false,
    },
    Src {
        name: "qwen3moe fixture",
        load: q3_fx,
        q3: true,
        real: false,
    },
    Src {
        name: "gpt-oss fixture k3",
        load: oss_fx_k3,
        q3: false,
        real: false,
    },
];

const MODELS: [Src; 3] = [
    Src {
        name: "Qwen3-30B-A3B pruned",
        load: q3_pruned,
        q3: true,
        real: true,
    },
    Src {
        name: "Qwen3-MOE-4x0.6B",
        load: q3_small,
        q3: true,
        real: true,
    },
    Src {
        name: "gpt-oss-20b",
        load: crate::testutil::gptoss_model,
        q3: false,
        real: true,
    },
];

/// Whether `src`'s experts can be resident here (qwen3moe's r8 twins:
/// sm_80+; gpt-oss's MXFP4: sm_61+, every GPU the tests run on).
fn twins(g: &Gpu, src: &Src) -> bool {
    !src.q3 || twin_gemm_ok(g.info().unwrap().cc).is_ok()
}

/// The placements a model's pools run at: every expert on the CPU, mixed
/// (one layer resident on a fixture, half of them on a real model), and
/// every layer (fixtures) or as many as fit (`Auto`, real models).
fn placements(src: &Src, m: &Model) -> Vec<GpuExperts> {
    let n = expert_layers(m).len();
    match src.real {
        false => vec![GpuExperts::N(0), GpuExperts::N(1), GpuExperts::N(n)],
        true => vec![GpuExperts::N(0), GpuExperts::N(n / 2), GpuExperts::Auto],
    }
}

/// `m`'s MoE net on `g`: a `ctx` cache of type `kv`, `want` layers'
/// experts resident.
fn net_at<'m, 'g>(
    g: &'g Gpu,
    km: &'g Module<'g>,
    mm: &'g Module<'g>,
    m: &'m Model,
    ctx: usize,
    kv: CacheKv,
    want: GpuExperts,
) -> MoeQwen3<'m, 'g> {
    MoeQwen3::new_with(g, km, mm, m, ctx, kv, false, true, want).unwrap()
}

/// The placement asked for is the one made (where the twins run here and
/// it fits: fixtures always; real models are told).
fn check_placement(g: &Gpu, src: &Src, net: &MoeQwen3, m: &Model, want: GpuExperts) -> String {
    let r = net.resident_layers();
    let what = format!("{} {want:?} (resident {r:?})", src.name);
    eprintln!("{what}: {}", net.describe(net.ctx));
    let n = expert_layers(m).len();
    if !twins(g, src) {
        eprintln!("{what}: no resident experts on this GPU (the r8 twins need sm_80+)");
        assert!(r.is_empty(), "{what}");
    } else if !src.real {
        let k = match want {
            GpuExperts::N(k) => k,
            GpuExperts::Auto => n,
        };
        assert_eq!(r.len(), k, "{what}");
    } else if want == GpuExperts::Auto {
        assert!(!r.is_empty(), "{what}: auto placed nothing");
    }
    what
}

/// Every MoE layer's experts resident.
fn all_resident(net: &MoeQwen3, m: &Model) -> bool {
    let n = expert_layers(m).len();
    n > 0 && net.resident_layers().len() == n
}

/// Prompt-like ids: a few repeats (the penalty bites) and spread-out ids
/// (`slots.rs`'s, for a small vocabulary too).
fn ids(n: usize, seed: u32, vocab: usize) -> Vec<u32> {
    let mut s = seed | 1;
    let v = vocab as u32;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            match (v > 400, i % 5 == 3) {
                (true, true) => (s % 50) + 100,
                (true, false) => s % (v - 300) + 200,
                (false, true) => s % 8,
                (false, false) => s % v,
            }
        })
        .collect()
}

/// `BatchLm::step` (`MoeQwen3::step` is the `Lm` decode step).
fn pstep<'g>(
    net: &MoeQwen3<'_, 'g>,
    p: &mut MoePool<'g>,
    rows: &[SeqRow],
) -> Result<Vec<RowOut>, StepError> {
    BatchLm::step(net, p, rows)
}

/// A result's bits: a pick, or each candidate's (logit bits, id).
fn out_bits(o: &RowOut) -> Vec<(u32, u32)> {
    match o {
        RowOut::Pick(t) => vec![(u32::MAX, *t)],
        RowOut::Cands(c) => c.iter().map(|c| (c.logit.to_bits(), c.id)).collect(),
    }
}

fn cand_bits(c: &[Cand]) -> Vec<(u32, u32)> {
    c.iter().map(|c| (c.logit.to_bits(), c.id)).collect()
}

/// Positions 0..n of a cache's rows (kvsave's image: every layer's K and
/// V, q8 scales after).
fn image(net: &MoeQwen3, c: &CudaCache, n: usize) -> Vec<u8> {
    let mut v = Vec::new();
    net.gpu.save_kv(c, 0, n, &mut v).unwrap();
    v
}

/// Slot `slot`'s positions 0..n (it holds their pages), through a view.
fn slot_image(net: &MoeQwen3, p: &MoePool, slot: usize, n: usize) -> Vec<u8> {
    let v = net.gpu.slot_view_bare(&p.p, slot).unwrap();
    image(net, &v, n)
}

/// One request's head in the tests.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Greedy,
    /// top_k, repeat penalty, seed.
    Sampled(usize, f32, u64),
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

/// The requests' heads: greedy and sampled mixed, sampled on the device (k
/// up to CAND_MAX: 256 on a real vocabulary, 20 on the fixtures' 64) and on
/// the host (top_k off).
fn kinds(vocab: usize) -> [Kind; 6] {
    let big = if vocab > 400 { 256 } else { 20 };
    [
        Kind::Greedy,
        Kind::Sampled(40, 1.1, 1),
        Kind::Sampled(1, 1.0, 2),
        Kind::Sampled(big, 1.3, 3),
        Kind::Greedy,
        Kind::Sampled(0, 1.05, 4),
    ]
}

/// A request run alone: its results per step, its tokens, its cache's KV.
struct Solo {
    outs: Vec<RowOut>,
    hist: Vec<u32>,
    kv: Vec<u8>,
}

/// The request alone through `Lm` (`feed_batch` of the prompt but its last
/// token, then `forward_argmax` / `forward_cands` per step) on a fresh
/// cache.
fn solo(net: &MoeQwen3, ctx: usize, prompt: &[u32], kind: Kind, steps: usize) -> Solo {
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
    let kv = image(net, &c.c, hist.len() - 1);
    Solo { outs, hist, kv }
}

/// The dense pool's checkpoints 2 and 3 on a MoE pool: the requests in
/// slots taken in a shuffled order over shuffled pages, rows in a new
/// shuffled order every step, greedy and sampled mixed, request 1 begun
/// alone (a plain cache, `adopt` copies its rows; or `via_view`, the slot's
/// view on the pool's lent scratch, `adopt` copies nothing) and handed over
/// at step 2, request 5 joining at step 9: every result, token and slot's
/// KV bytes == `refs` (the requests alone).
#[allow(clippy::too_many_arguments)]
fn any_order(
    net: &MoeQwen3,
    ctx: usize,
    kinds: &[Kind],
    prompts: &[Vec<u32>],
    refs: &[Solo],
    steps: usize,
    via_view: bool,
    seed: u64,
    what: &str,
) {
    let nr = kinds.len();
    let slots = nr + 1;
    let pages = slots * ctx.div_ceil(PAGE) + 3;
    let mut p = net.new_pool_with(slots, ctx, pages, Some(seed)).unwrap();
    let mut perm = 0x9e37_79b9u32 ^ seed as u32;
    let mut rnd = |n: usize| {
        perm ^= perm << 13;
        perm ^= perm >> 17;
        perm ^= perm << 5;
        perm as usize % n
    };
    let mut slot_of: Vec<usize> = (0..slots).collect();
    for i in (1..slots).rev() {
        slot_of.swap(i, rnd(i + 1));
    }
    let (handed, late, handed_at, late_at) = (1usize, 5usize, 5usize, 9usize);
    let mut hist: Vec<Vec<u32>> = prompts.to_vec();
    let mut sms: Vec<Option<Sampler>> = (kinds.iter())
        .map(|k| match *k {
            Kind::Greedy => None,
            Kind::Sampled(k, pen, seed) => Some(sampler(k, pen, seed)),
        })
        .collect();
    let mut done = vec![0usize; nr];
    let mut c = match via_view {
        false => net.new_cache(ctx),
        true => {
            // The `Lm` calls take no pages: reserved first.
            let n = prompts[handed].len() + handed_at;
            assert_eq!(net.reserve(&mut p, slot_of[handed], n), Ok(0), "{what}");
            let mut c = net.slot_cache(&p, slot_of[handed]).unwrap();
            net.lend_scratch(&mut p, &mut c).unwrap();
            c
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
            assert_eq!(
                cand_bits(&cs),
                out_bits(&refs[handed].outs[done[handed]]),
                "{what}: request {handed} alone, step {}",
                done[handed]
            );
            h.push(s.pick(&cs));
            done[handed] += 1;
        }
    }
    if via_view {
        net.return_scratch(&mut p, &mut c).unwrap();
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
            let copied = (net.gpu)
                .adopt_cache(&mut p.p, slot_of[handed], &c.c, n)
                .unwrap();
            assert_eq!(copied == 0, via_view, "{what}: adopt copies iff not a view");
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
        let specs: Vec<Option<CandSpec>> = (live.iter())
            .map(|&i| sms[i].as_ref().map(|s| s.cfg.spec()))
            .collect();
        let rows: Vec<SeqRow> = (live.iter().zip(&specs))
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
        let outs = pstep(net, &mut p, &rows).unwrap();
        for (&i, o) in live.iter().zip(outs) {
            let at = format!("{what} view {via_view} request {i} step {}", done[i]);
            assert_eq!(out_bits(&o), out_bits(&refs[i].outs[done[i]]), "{at}");
            let next = match (&o, sms[i].as_mut()) {
                (RowOut::Pick(t), None) => *t,
                (RowOut::Cands(cs), Some(s)) => s.pick(cs),
                _ => panic!("{at}: a result of another head"),
            };
            hist[i].push(next);
            done[i] += 1;
        }
        #[cfg(debug_assertions)]
        net.check_pages(&p);
    }
    for i in 0..nr {
        let at = format!("{what} view {via_view} request {i}");
        assert_eq!(done[i], steps, "{at}");
        assert_eq!(hist[i], refs[i].hist, "{at}: tokens");
        let n = hist[i].len() - 1;
        assert!(
            slot_image(net, &p, slot_of[i], n) == refs[i].kv,
            "{at}: KV bytes"
        );
    }
}

/// `any_order` on `src` at each placement, f16 and (`kvs`) q8, every pool
/// against one reference per cache type: the requests alone, experts on
/// the CPU. `lens`: the prompts' lengths; `ctx`: a slot's; `net_ctx`: the
/// net's planned context (what `Auto` places the experts after).
fn steps_any_order(
    g: &Gpu,
    src: &Src,
    kvs: &[CacheKv],
    lens: &[usize],
    ctx: usize,
    net_ctx: usize,
) {
    let Some(m0) = (src.load)() else {
        return;
    };
    let km = Kernels::module_for(g, &m0).unwrap();
    let mm = Kernels::moe_module_for(g, &m0).unwrap();
    let steps = 24;
    for &kv in kvs {
        let (kinds, prompts, refs) = {
            // Afresh: a build releases an in-memory model's repacked bytes.
            let mr = (src.load)().unwrap();
            let net = net_at(g, &km, &mm, &mr, net_ctx, kv, GpuExperts::N(0));
            let v = net.vocab();
            let kinds = kinds(v);
            let prompts: Vec<Vec<u32>> = (0..kinds.len())
                .map(|i| ids(lens[i], 1000 + i as u32, v))
                .collect();
            // Alone on a cache of the net's context, not the slot's: a
            // slot's length changes no bit (serve against gen).
            let refs: Vec<Solo> = (0..kinds.len())
                .map(|i| solo(&net, net_ctx, &prompts[i], kinds[i], steps))
                .collect();
            (kinds, prompts, refs)
        };
        for (wi, want) in placements(src, &m0).into_iter().enumerate() {
            let m = (src.load)().unwrap();
            let net = net_at(g, &km, &mm, &m, net_ctx, kv, want);
            let what = format!("{} {kv:?}", check_placement(g, src, &net, &m, want));
            for via_view in [false, true] {
                // A real model's full placement leaves room for the pool
                // and one context's scratch, not a second cache.
                if !via_view && src.real && want == GpuExperts::Auto {
                    continue;
                }
                let seed = 0x5eed + 16 * wi as u64 + via_view as u64;
                any_order(
                    &net, ctx, &kinds, &prompts, &refs, steps, via_view, seed, &what,
                );
            }
            eprintln!("{what}: pool == solo");
        }
    }
}

/// Checkpoints 2 and 3 (`slots.rs`) on the fixtures at three placements,
/// f16 (qwen3moe: q8 too): results, tokens and KV bytes == alone.
#[test]
fn moe_pool_steps_match_solo_in_any_order() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    for src in FIXTURES {
        let kvs: &[CacheKv] = match src.q3 {
            true => &[CacheKv::F16, CacheKv::Q8 { group: 0 }],
            false => &[CacheKv::F16],
        };
        // (62 + 24 steps: a row's window of 4 straddles page 1's start.)
        steps_any_order(&g, &src, kvs, &[5, 62, 70, 1, 100, 23], 160, 1024);
    }
}

/// `moe_pool_steps_match_solo_in_any_order` on the real test models where
/// they are, placements none / half / auto: the pruned 30B (f16 and q8),
/// 4x0.6B, and gpt-oss-20b with prompts up to 200 tokens (+ 24 steps: past
/// its 128-token window and 3 pages).
#[test]
fn moe_pool_steps_match_solo_models() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    for src in MODELS {
        let (kvs, lens): (&[CacheKv], [usize; 6]) = match src.q3 {
            true => (
                &[CacheKv::F16, CacheKv::Q8 { group: 0 }],
                [5, 37, 70, 1, 100, 23],
            ),
            false => (&[CacheKv::F16], [5, 37, 70, 1, 200, 23]),
        };
        steps_any_order(&g, &src, kvs, &lens, 256, 2048);
    }
}

/// A 1-row step == `forward` (a sampled row with top_k off: the host takes
/// the row's logits, so the candidates are every logit, bit for bit; then
/// greedy == the argmax) and its KV == the cache's, at every placement: the
/// resident layers' `enqueue(1)` + `moe_add` against decode's `enqueue_add`,
/// `moe_layer` on a CPU layer either way.
#[test]
fn moe_pool_one_row_step() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let ctx = 160;
    for src in FIXTURES.iter().chain(&MODELS) {
        let Some(m0) = (src.load)() else {
            continue;
        };
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        for want in placements(src, &m0) {
            let m = (src.load)().unwrap();
            let net = net_at(&g, &km, &mm, &m, 1024, CacheKv::F16, want);
            let what = check_placement(&g, src, &net, &m, want);
            let prompt = ids(70, 3, net.vocab());
            let n = prompt.len();
            let spec = CandSpec {
                k: ALL,
                penalty: 1.0,
                last_n: 0,
            };
            let (want_c, want_t, want_kv) = {
                let mut c = net.new_cache(ctx);
                net.feed_batch(&prompt[..n - 1], 0, &mut c);
                let mut l = net.forward(prompt[n - 1], n - 1, &mut c);
                let t = crate::argmax(&l);
                (
                    crate::sample::cands(&mut l, &spec, &prompt),
                    t,
                    image(&net, &c.c, n),
                )
            };
            let mut p = net
                .new_pool_with(3, ctx, 3 * ctx.div_ceil(PAGE), Some(7))
                .unwrap();
            net.feed_slot(&mut p, 1, &prompt[..n - 1], 0).unwrap();
            let row = SeqRow {
                token: prompt[n - 1],
                pos: n - 1,
                slot: 1,
                head: RowHead::Sample {
                    spec,
                    recent: &prompt,
                    mask: None,
                },
            };
            let got = pstep(&net, &mut p, &[row]).unwrap();
            assert_eq!(got.len(), 1);
            assert_eq!(out_bits(&got[0]), cand_bits(&want_c), "{what}: logits");
            assert!(slot_image(&net, &p, 1, n) == want_kv, "{what}: KV");
            // Greedy, the same position again (its rows rewritten, the same
            // bits).
            let row = SeqRow {
                head: RowHead::Argmax,
                ..row
            };
            let got = pstep(&net, &mut p, &[row]).unwrap();
            assert_eq!(got, vec![RowOut::Pick(want_t)], "{what}: greedy");
            assert!(slot_image(&net, &p, 1, n) == want_kv, "{what}: KV again");
            eprintln!("{what}: 1-row step == forward");
        }
    }
}

/// `t` fed into slot `slot` from position `at` in `chunks` (cycled).
fn feed_chunks<'g>(
    net: &MoeQwen3<'_, 'g>,
    p: &mut MoePool<'g>,
    slot: usize,
    t: &[u32],
    at: usize,
    chunks: &[usize],
) {
    let mut i = 0;
    for n in chunks.iter().cycle() {
        let e = (i + n).min(t.len());
        net.feed_slot(p, slot, &t[i..e], at + i).unwrap();
        i = e;
        if i == t.len() {
            break;
        }
    }
}

/// `feed_slot` in odd chunks (1, 2, 3, 5, 13, 64, 86, 130) into shuffled
/// pages, beside another slot's rows == `feed_batch`'s KV bytes and next
/// logits (a 1-row step, top_k off), at every placement.
#[test]
fn moe_pool_feed_matches_feed_batch() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let ctx = 448;
    for src in FIXTURES {
        let m0 = (src.load)().unwrap();
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        for want in placements(&src, &m0) {
            let m = (src.load)().unwrap();
            let net = net_at(&g, &km, &mm, &m, 1024, CacheKv::F16, want);
            let what = check_placement(&g, &src, &net, &m, want);
            let v = net.vocab();
            let prompt = ids(411, 21, v);
            let n = prompt.len();
            let spec = CandSpec {
                k: ALL,
                penalty: 1.0,
                last_n: 0,
            };
            let mut c = net.new_cache(ctx);
            net.feed_batch(&prompt[..n - 1], 0, &mut c);
            let want_kv = image(&net, &c.c, n - 1);
            let mut l = net.forward(prompt[n - 1], n - 1, &mut c);
            let want_c = crate::sample::cands(&mut l, &spec, &prompt);
            let mut p = net
                .new_pool_with(2, ctx, 2 * ctx.div_ceil(PAGE) + 2, Some(0xfeed))
                .unwrap();
            let other = ids(150, 22, v);
            feed_chunks(&net, &mut p, 0, &other, 0, &[77]);
            let other_kv = slot_image(&net, &p, 0, other.len());
            feed_chunks(
                &net,
                &mut p,
                1,
                &prompt[..n - 1],
                0,
                &[1, 2, 3, 5, 13, 64, 86, 130],
            );
            assert!(slot_image(&net, &p, 1, n - 1) == want_kv, "{what}: KV");
            assert!(
                slot_image(&net, &p, 0, other.len()) == other_kv,
                "{what}: the other slot"
            );
            let row = SeqRow {
                token: prompt[n - 1],
                pos: n - 1,
                slot: 1,
                head: RowHead::Sample {
                    spec,
                    recent: &prompt,
                    mask: None,
                },
            };
            let got = pstep(&net, &mut p, &[row]).unwrap();
            assert_eq!(out_bits(&got[0]), cand_bits(&want_c), "{what}: next logits");
            eprintln!("{what}: feed_slot == feed_batch");
        }
    }
}

/// Paged pool life (`slots.rs`'s `paged_release_refeed_four_families`,
/// the backend half of the engine's preemption: `drop_rows` then feeding
/// again) on `src` at `want`, over shuffled pages: prompts fed in uneven
/// chunks, a slot's pages released (to 0) and taken by another, a prefix
/// kept (to a mid-page position) and the rest fed again; out of pages
/// `reserve` says how many are short and takes none, `feed_slot` refuses;
/// then steps of both slots: results, tokens and KV bytes == alone. Then
/// the RAM tier's half (`pool_page_io`, what `Backend::page_out` /
/// `page_in` run): a slot's pages from page 3 on copied out, released,
/// taken again (other pages) and copied back: the same bytes, and the next
/// step == alone. A step past the pages is refused before any work.
fn release_refeed(g: &Gpu, src: &Src, want: GpuExperts, kv: CacheKv, scale: usize) {
    let Some(m) = (src.load)() else {
        return;
    };
    let km = Kernels::module_for(g, &m).unwrap();
    let mm = Kernels::moe_module_for(g, &m).unwrap();
    let net = net_at(g, &km, &mm, &m, 1024, kv, want);
    let what = format!("{} {kv:?}", check_placement(g, src, &net, &m, want));
    let (ctx, steps) = (768usize, 6usize);
    let v = net.vocab();
    let (la, lb, lc, keep) = (601 / scale, 300 / scale, 421 / scale, 200 / scale);
    let (a, b, c) = (ids(la, 11, v), ids(lb, 12, v), ids(lc, 13, v));
    // (An image is page by page, every layer's rows within a page: a
    // mid-page prefix of a longer one isn't the shorter one. A's alone at
    // both lengths.)
    let ref_a = solo(&net, ctx, &a, Kind::Greedy, steps);
    let ref_a1 = solo(&net, ctx, &a, Kind::Greedy, steps + 1);
    let ref_c = solo(&net, ctx, &c, Kind::Greedy, steps);
    let need = (la + steps + 1).div_ceil(PAGE) + (lc + steps).div_ceil(PAGE);
    let mut p = net.new_pool_with(3, ctx, need + 2, Some(0xfeed)).unwrap();
    feed_chunks(&net, &mut p, 0, &a[..la - 1], 0, &[37, 1, 64, 63, 200]);
    feed_chunks(&net, &mut p, 1, &b, 0, &[100, 1, 64, 63, 200]);
    // Slot 1 gone: C takes its pages; A keeps `keep` positions and refeeds.
    net.release(&mut p, 1, 0).unwrap();
    feed_chunks(&net, &mut p, 2, &c[..lc - 1], 0, &[129, 1, 64, 63, 200]);
    net.release(&mut p, 0, keep).unwrap();
    assert_eq!(
        net.pages(&p).unwrap().held[0],
        keep.div_ceil(PAGE),
        "{what}"
    );
    feed_chunks(
        &net,
        &mut p,
        0,
        &a[keep..la - 1],
        keep,
        &[65, 1, 64, 63, 200],
    );
    // Out of pages.
    let before = net.pages(&p).unwrap();
    let short = net.reserve(&mut p, 1, ctx).unwrap();
    assert_eq!(short, ctx.div_ceil(PAGE) - before.free, "{what}");
    assert_eq!(net.pages(&p).unwrap(), before, "{what}: nothing taken");
    let over = ids((before.free + 1) * PAGE, 14, v);
    assert!(net.feed_slot(&mut p, 1, &over, 0).is_err(), "{what}");
    assert_eq!(net.pages(&p).unwrap(), before, "{what}");
    let mut hist = [a.clone(), c.clone()];
    let refs = [&ref_a1, &ref_c];
    for k in 0..steps {
        greedy_step(&net, &mut p, &mut hist, &[(0, 0), (1, 2)], &refs, k, &what);
    }
    assert_eq!(hist[0], ref_a.hist, "{what}: tokens");
    assert_eq!(hist[1], ref_c.hist, "{what}: tokens");
    let na = la - 1 + steps;
    assert!(slot_image(&net, &p, 0, na) == ref_a.kv, "{what}: A's KV");
    assert!(
        slot_image(&net, &p, 2, lc - 1 + steps) == ref_c.kv,
        "{what}: C's KV"
    );
    // The RAM tier's page copies of A's pages 3.. (`Backend::page_out` /
    // `page_in` are these calls on the GPU half).
    let pb = net
        .gpu
        .pool_page_bytes(&p.p)
        .expect("a MoE pool has a page image");
    let held = net.slot_pages(&p, 0).len();
    let mut host = net.gpu.gpu().host_alloc(pb * held).unwrap();
    let img = slot_image(&net, &p, 0, held * PAGE);
    for pg in 3..held {
        (net.gpu)
            .pool_page_io(&p.p, 0, pg, &mut host, pb * pg, false)
            .unwrap();
    }
    net.release(&mut p, 0, 3 * PAGE).unwrap();
    // Another slot takes the freed pages first: A's come back elsewhere.
    assert_eq!(net.reserve(&mut p, 1, 2 * PAGE), Ok(0), "{what}");
    assert_eq!(net.reserve(&mut p, 0, held * PAGE), Ok(0), "{what}");
    for pg in 3..held {
        (net.gpu)
            .pool_page_io(&p.p, 0, pg, &mut host, pb * pg, true)
            .unwrap();
    }
    assert!(
        slot_image(&net, &p, 0, held * PAGE) == img,
        "{what}: pages copied out and back"
    );
    greedy_step(&net, &mut p, &mut hist, &[(0, 0)], &refs, steps, &what);
    assert_eq!(hist[0], ref_a1.hist, "{what}: tokens after the copies");
    assert!(
        slot_image(&net, &p, 0, na + 1) == ref_a1.kv,
        "{what}: A's KV after the copies"
    );
    // A step whose row needs a page none is free for: refused.
    net.release(&mut p, 1, 0).unwrap();
    let free = net.pages(&p).unwrap().free;
    assert_eq!(net.reserve(&mut p, 1, free * PAGE), Ok(0), "{what}");
    let row = SeqRow {
        token: 5,
        pos: free * PAGE,
        slot: 1,
        head: RowHead::Argmax,
    };
    let before = net.pages(&p).unwrap();
    assert!(
        matches!(pstep(&net, &mut p, &[row]), Err(StepError::Input(_))),
        "{what}: a step past the pages"
    );
    assert_eq!(net.pages(&p).unwrap(), before, "{what}");
    #[cfg(debug_assertions)]
    net.check_pages(&p);
    eprintln!("{what}: release, refeed, page copies == alone");
}

/// One step of greedy rows `(request, slot)` of `which`, each request's
/// result == its `refs`' at step `k`; the picks grow `hist`.
#[allow(clippy::too_many_arguments)]
fn greedy_step<'g>(
    net: &MoeQwen3<'_, 'g>,
    p: &mut MoePool<'g>,
    hist: &mut [Vec<u32>],
    which: &[(usize, usize)],
    refs: &[&Solo],
    k: usize,
    what: &str,
) {
    let rows: Vec<SeqRow> = (which.iter())
        .map(|&(i, slot)| SeqRow {
            token: hist[i][hist[i].len() - 1],
            pos: hist[i].len() - 1,
            slot,
            head: RowHead::Argmax,
        })
        .collect();
    let outs = pstep(net, p, &rows).unwrap();
    for (&(i, _), o) in which.iter().zip(outs) {
        assert_eq!(o, refs[i].outs[k], "{what}: request {i} step {k}");
        let RowOut::Pick(t) = o else { unreachable!() };
        hist[i].push(t);
    }
}

/// `release_refeed` on the fixtures at every placement (qwen3moe: the q8
/// cache too, its scale rows in the page copies).
#[test]
fn moe_pool_release_refeed() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    for src in FIXTURES {
        let m = (src.load)().unwrap();
        let kvs: &[CacheKv] = match src.q3 {
            true => &[CacheKv::F16, CacheKv::Q8 { group: 0 }],
            false => &[CacheKv::F16],
        };
        for want in placements(&src, &m) {
            for &kv in kvs {
                release_refeed(&g, &src, want, kv, 1);
            }
        }
    }
}

/// `release_refeed` on the real test models where they are, mixed
/// placement (half the MoE layers resident), prompts of a third the
/// length.
#[test]
fn moe_pool_release_refeed_models() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    for src in MODELS {
        let Some(m) = (src.load)() else {
            continue;
        };
        let half = GpuExperts::N(expert_layers(&m).len() / 2);
        drop(m);
        release_refeed(&g, &src, half, CacheKv::F16, 3);
    }
}

/// The single-request path's calls on cache `c`: a prefill in two passes,
/// 20 decode steps (graphed), a drafting verify pass; the picks.
fn view_script<'g>(net: &MoeQwen3<'_, 'g>, prompt: &[u32], c: &mut MoeCache<'g>) -> Vec<u32> {
    net.feed_batch(&prompt[..70], 0, c);
    net.feed_batch(&prompt[70..100], 70, c);
    let mut tok = prompt[100];
    let mut out = Vec::new();
    for i in 0..20 {
        tok = net.forward_argmax(tok, 100 + i, c);
        out.push(tok);
    }
    let guess = out[..5].to_vec();
    out.extend(net.verify_argmax(&guess, 120, c));
    out
}

/// Positions `view_script` writes.
const VIEW_N: usize = 125;

/// The single-request path in a slot (serve's `lend_solo`: the slot's view,
/// its batched passes on the pool's lent scratch, its decode steps on its
/// own with their graphs) == a plain cache: picks and KV bytes, every other
/// slot's bytes untouched; the same view moved to another slot
/// (`move_slot_cache`) drops its decode graphs and runs again == a plain
/// cache; `adopt` of it into its slot copies nothing, into another is
/// refused; while lent the pool refuses to feed or step, and a batched
/// pass on a view without the pool's scratch is an Err. Every placement.
#[test]
fn moe_pool_view_matches_cache() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let ctx = 192;
    for src in FIXTURES {
        let m0 = (src.load)().unwrap();
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        for want in placements(&src, &m0) {
            let m = (src.load)().unwrap();
            let mut net = net_at(&g, &km, &mm, &m, 1024, CacheKv::F16, want);
            net.gpu.graphs = true;
            let what = check_placement(&g, &src, &net, &m, want);
            let v = net.vocab();
            let prompt = ids(130, 77, v);
            let mut plain = net.new_cache(ctx);
            let want_t = view_script(&net, &prompt, &mut plain);
            let want_kv = image(&net, &plain.c, VIEW_N);
            let mut p = net
                .new_pool_with(3, ctx, 3 * ctx.div_ceil(PAGE) + 3, Some(9))
                .unwrap();
            let other = ids(30, 5, v);
            net.feed_slot(&mut p, 2, &other, 0).unwrap();
            let other_kv = slot_image(&net, &p, 2, 30);
            let mut view: Option<MoeCache> = None;
            for slot in [0, 1] {
                let at = format!("{what} slot {slot}");
                assert_eq!(net.reserve(&mut p, slot, ctx), Ok(0), "{at}");
                let mut c = match view.take() {
                    None => net.slot_cache(&p, slot).unwrap(),
                    Some(mut c) => {
                        let gen0 = c.c.graph_gen;
                        net.move_slot_cache(&p, &mut c, slot).unwrap();
                        assert_ne!(c.c.graph_gen, gen0, "{at}: moved, its graphs go");
                        let held_gen = c.moe_parts().1.graphs_held().1;
                        assert_eq!(held_gen, gen0, "{at}: dropped at its next step");
                        c
                    }
                };
                // Without the pool's scratch: a batched pass is an Err.
                let e = net.try_run(&mut c, Pass::Tokens(&prompt[..10], 0, Head::No));
                assert!(e.is_err_and(|e| e.contains("lend_scratch")), "{at}");
                net.lend_scratch(&mut p, &mut c).unwrap();
                // While lent, the pool waits for it.
                assert!(net.feed_slot(&mut p, 2, &other[..1], 30).is_err(), "{at}");
                let row = SeqRow {
                    token: other[0],
                    pos: 30,
                    slot: 2,
                    head: RowHead::Argmax,
                };
                assert!(
                    matches!(pstep(&net, &mut p, &[row]), Err(StepError::Input(_))),
                    "{at}"
                );
                assert_eq!(view_script(&net, &prompt, &mut c), want_t, "{at}: picks");
                // Its decode steps' graphs: captured on its own scratch, for
                // this cache generation.
                let (held, held_gen) = c.moe_parts().1.graphs_held();
                assert!(held > 0, "{at}: decode graphs");
                assert_eq!(held_gen, c.c.graph_gen, "{at}");
                net.return_scratch(&mut p, &mut c).unwrap();
                assert!(slot_image(&net, &p, slot, VIEW_N) == want_kv, "{at}: KV");
                assert!(slot_image(&net, &p, 2, 30) == other_kv, "{at}: slot 2");
                assert_eq!(
                    (net.gpu).adopt_cache(&mut p.p, slot, &c.c, VIEW_N),
                    Ok(0),
                    "{at}: adopt copies nothing"
                );
                assert!(net.adopt(&mut p, 2, &c, VIEW_N).is_err(), "{at}");
                view = Some(c);
            }
            assert!(net.slot_cache(&p, 3).is_err(), "{what}");
            eprintln!("{what}: a slot view == a plain cache");
        }
    }
}

/// A small run of 3 requests (greedy, sampled on the device, sampled on the
/// host) in a pool: fed, then 8 steps of 3, 2 and 1 rows; every result.
fn small_run<'g>(net: &MoeQwen3<'_, 'g>, p: &mut MoePool<'g>) -> Vec<Vec<(u32, u32)>> {
    let v = net.vocab();
    let mut hist: Vec<Vec<u32>> = (0..3).map(|i| ids(20 + 17 * i, 40 + i as u32, v)).collect();
    for (i, h) in hist.iter().enumerate() {
        net.feed_slot(p, i, &h[..h.len() - 1], 0).unwrap();
    }
    let specs = [
        None,
        Some(CandSpec {
            k: 10,
            penalty: 1.2,
            last_n: 16,
        }),
        Some(CandSpec {
            k: ALL,
            penalty: 1.0,
            last_n: 0,
        }),
    ];
    let mut out = Vec::new();
    for step in 0..8 {
        let live: Vec<usize> = (0..3).filter(|&i| step < 8 - 2 * i).collect();
        let rows: Vec<SeqRow> = (live.iter())
            .map(|&i| {
                let h = &hist[i];
                SeqRow {
                    token: h[h.len() - 1],
                    pos: h.len() - 1,
                    slot: i,
                    head: match specs[i] {
                        None => RowHead::Argmax,
                        Some(spec) => RowHead::Sample {
                            spec,
                            recent: h,
                            mask: None,
                        },
                    },
                }
            })
            .collect();
        let outs = pstep(net, p, &rows).unwrap();
        for (&i, o) in live.iter().zip(outs) {
            let next = match &o {
                RowOut::Pick(t) => *t,
                RowOut::Cands(c) => c[0].id,
            };
            out.push(out_bits(&o));
            hist[i].push(next);
        }
    }
    out
}

/// Graphs (design §2.4): every MoE layer resident: a step is captured (the
/// pool's step graphs, `(rows, greedy, sampled)` each) and gives the bits
/// of the same step kernel by kernel (graphs off); any CPU layer: none
/// captured (its round trip waits on the stream); the profile on: none
/// captured (its segments are timed), the same bits, the steps summed by
/// their rows (`step_sum`), a CPU layer's distinct experts in range. Then
/// serve's hand-over cycle on the captured steps (PR B's `lend_solo`): a
/// free slot's view runs the single-request path on the pool's lent
/// scratch (its prefill and verify passes rewrite the buffers the step
/// graphs hold) == a plain cache, gives it back, and the same steps again
/// replay the graphs, none captured anew: the same bits.
#[test]
fn moe_pool_graphs() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let ctx = 128usize;
    for src in FIXTURES {
        let m0 = (src.load)().unwrap();
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        let mut base: Option<Vec<Vec<(u32, u32)>>> = None;
        for want in placements(&src, &m0) {
            let m = (src.load)().unwrap();
            let mut net = net_at(&g, &km, &mm, &m, 1024, CacheKv::F16, want);
            let what = check_placement(&g, &src, &net, &m, want);
            let all = all_resident(&net, &m);
            // Slots 0..3 for `small_run`, 3 for the view.
            let pages = 4 * ctx.div_ceil(PAGE);
            net.gpu.graphs = true;
            let prompt = ids(130, 77, net.vocab());
            let want_t = view_script(&net, &prompt, &mut net.new_cache(ctx));
            let mut p = net.new_pool_with(4, ctx, pages, Some(3)).unwrap();
            let on = small_run(&net, &mut p);
            let held = p.p.graphs_held();
            assert_eq!(held > 0, all, "{what}: {held} captured steps");
            assert_eq!(net.reserve(&mut p, 3, ctx), Ok(0), "{what}");
            let mut c = net.slot_cache(&p, 3).unwrap();
            net.lend_scratch(&mut p, &mut c).unwrap();
            assert_eq!(view_script(&net, &prompt, &mut c), want_t, "{what}: view");
            net.return_scratch(&mut p, &mut c).unwrap();
            assert!(small_run(&net, &mut p) == on, "{what}: after a lend");
            assert_eq!(p.p.graphs_held(), held, "{what}: replayed, none new");
            net.gpu.graphs = false;
            let mut q = net.new_pool_with(4, ctx, pages, Some(4)).unwrap();
            assert!(small_run(&net, &mut q) == on, "{what}: graphs on vs off");
            assert_eq!(q.p.graphs_held(), 0, "{what}");
            net.gpu.graphs = true;
            let mut r = net.new_pool_with(4, ctx, pages, None).unwrap();
            let n_layers = net.gpu.n_layers;
            match r.s.as_mut() {
                Some(Scratch::Moe(mb, _)) => mb.profile_on(n_layers),
                _ => unreachable!(),
            }
            assert!(small_run(&net, &mut r) == on, "{what}: profile on");
            // The profiled steps by rows (3, 2, 1 of them: 8 steps, short of
            // a report): a CPU layer ran k..=min(rows k, n_expert) distinct
            // experts a step, a resident layer none counted; every layer's
            // launch (the host's issuing, then its sync) is some time and
            // less than its GPU segment.
            let d = net.gpu.moe.unwrap();
            let resident = net.resident_layers();
            let st = match r.s.as_ref() {
                Some(Scratch::Moe(mb, _)) => mb.profiled_steps(),
                _ => unreachable!(),
            };
            let by_rows: Vec<(usize, f64)> = st.iter().map(|x| (x.rows, x.steps)).collect();
            assert_eq!(by_rows, [(1, 2.0), (2, 2.0), (3, 4.0)], "{what}");
            for x in &st {
                let rows = x.rows;
                for (l, &u) in x.used.iter().enumerate() {
                    let hi = (rows * d.k).min(d.n_expert) as f64;
                    match resident.contains(&(net.gpu.first + l)) {
                        true => assert_eq!(u, 0.0, "{what}: {rows} rows, layer {l}"),
                        false => assert!(
                            u >= d.k as f64 && u <= hi,
                            "{what}: {rows} rows, layer {l}: {u} experts a step"
                        ),
                    }
                    let (a, g) = (x.launch[l], x.gpu[l]);
                    assert!(
                        a > 0.0 && a < g,
                        "{what}: {rows} rows, layer {l}: launch {a} s, gpu segment {g} s"
                    );
                }
            }
            assert_eq!(
                r.p.graphs_held(),
                0,
                "{what}: profile on: uncaptured (its segments timed)"
            );
            // Every placement, the same bits.
            match &base {
                None => base = Some(on),
                Some(b) => assert!(*b == on, "{what}: differs from N(0)"),
            }
            eprintln!("{what}: {held} captured steps, the same bits");
        }
    }
}

/// deepseek2 (MLA: no paged or multi-sequence pass) has no pool: `new_pool`
/// and `new_pool_paged` are the M9b Err, before anything is made.
#[test]
fn moe_pool_deepseek2_refused() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    use crate::model::deepseek2_tests::{Opt, ds2_fixture};
    let km = Kernels::module(&g).unwrap();
    let ml = Kernels::mla_module(&g).unwrap();
    let o = Opt {
        q_lora: false,
        yarn: false,
    };
    let m = ds2_fixture(o, crate::quant::Q8_0).0;
    let net = net_at(&g, &km, &ml, &m, 160, CacheKv::F16, GpuExperts::N(0));
    for e in [
        net.new_pool(2, 128).err(),
        net.new_pool_paged(2, 128, 4).err(),
    ] {
        let e = e.expect("deepseek2: refused");
        assert!(e.contains("deepseek2") && e.contains("M9b"), "{e}");
    }
}

/// A caller's absurd sizes through `BatchLm for MoeQwen3` (#288's
/// second-family review, MUSTs 1 and 2: the public pool calls this PR
/// opens reach the dense pool's checks): pool shapes past the device's
/// u32 rows and i32 positions, more slots than a pass's rows, a feed's
/// start near usize::MAX, a row's position past the slot are Errs before
/// anything is allocated or written, never a panic (debug) or a wrapped
/// size (release). The pool then feeds and steps a fresh pool's bits.
#[test]
fn moe_pool_refuses_absurd_sizes() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let src = &FIXTURES[0];
    let Some(m) = (src.load)() else {
        return;
    };
    let km = Kernels::module_for(&g, &m).unwrap();
    let mm = Kernels::moe_module_for(&g, &m).unwrap();
    let ctx = 160;
    let net = net_at(&g, &km, &mm, &m, 1024, CacheKv::F16, GpuExperts::N(0));
    let pos_max = i32::MAX as usize;
    for (slots, c, pages) in [
        (usize::MAX, 1, 1),
        (1 << 36, 1, 1),
        (usize::MAX, usize::MAX, 1),
        (2, pos_max + 1, 4),
        (2, ctx, usize::MAX),
        (1 << 20, 1 << 20, 4),
        (100_000, ctx, 4),
    ] {
        let e = net.new_pool_paged(slots, c, pages).err();
        let e = e.unwrap_or_else(|| panic!("{slots} x {c}, {pages} pages: a pool"));
        eprintln!("{} {slots} x {c}, {pages} pages: {e}", src.name);
    }
    for (slots, c) in [(usize::MAX, 1), (2, usize::MAX), (usize::MAX, usize::MAX)] {
        let e = net.new_pool(slots, c).err();
        let e = e.unwrap_or_else(|| panic!("{slots} x {c}: a pool"));
        eprintln!("{} {slots} x {c}: {e}", src.name);
    }
    let mut p = net.new_pool_with(3, ctx, 12, Some(7)).unwrap();
    let t = ids(2, 9, net.vocab());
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
        let e = pstep(&net, &mut p, &[row]);
        assert!(matches!(e, Err(StepError::Input(_))), "a row at {pos}");
    }
    assert!(net.slot_pages(&p, 1).is_empty(), "nothing taken");
    let prompt = ids(70, 3, net.vocab());
    let mut fresh = net.new_pool_with(3, ctx, 12, Some(7)).unwrap();
    let mut got = Vec::new();
    for p in [&mut p, &mut fresh] {
        net.feed_slot(p, 1, &prompt[..69], 0).unwrap();
        let row = SeqRow {
            token: prompt[69],
            pos: 69,
            slot: 1,
            head: RowHead::Argmax,
        };
        let out = pstep(&net, p, &[row]).unwrap();
        got.push((out, slot_image(&net, p, 1, 70)));
    }
    assert!(got[0] == got[1], "after the refused calls");
    eprintln!(
        "{}: absurd sizes refused, then a fresh pool's bits",
        src.name
    );
}

/// The wide step's heads (request `i`'s is `i % 4`): greedy; sampled on the
/// device (k 10, a penalty); on the host (top_k off: every logit); masked
/// to two ids (the device's CAND_MAX best, here all 64 of the fixtures'
/// tokens, then `masked_prefix`; the row-logits fallback needs a vocabulary
/// past CAND_MAX: the dense pool's constrained test).
const WIDE_DEV: CandSpec = CandSpec {
    k: 10,
    penalty: 1.2,
    last_n: 16,
};
const WIDE_ALL: CandSpec = CandSpec {
    k: ALL,
    penalty: 1.0,
    last_n: 0,
};

fn wide_head<'a>(i: usize, recent: &'a [u32], mask: &'a TokenMask) -> RowHead<'a> {
    match i % 4 {
        0 => RowHead::Argmax,
        1 => RowHead::Sample {
            spec: WIDE_DEV,
            recent,
            mask: None,
        },
        2 => RowHead::Sample {
            spec: WIDE_ALL,
            recent,
            mask: None,
        },
        _ => RowHead::Sample {
            spec: WIDE_DEV,
            recent,
            mask: Some(mask),
        },
    }
}

/// A result's next token (the best candidate: no sampler).
fn wide_next(o: &RowOut) -> u32 {
    match o {
        RowOut::Pick(t) => *t,
        RowOut::Cands(c) => c[0].id,
    }
}

/// A request alone (`wide_solo`): each step's result bits, its tokens, its
/// KV.
type WideRef = (Vec<Vec<(u32, u32)>>, Vec<u32>, Vec<u8>);

/// Request `i` alone through `Lm` with `wide_head`'s head.
fn wide_solo(
    net: &MoeQwen3,
    ctx: usize,
    i: usize,
    prompt: &[u32],
    mask: &TokenMask,
    steps: usize,
) -> WideRef {
    let mut c = net.new_cache(ctx);
    let n = prompt.len();
    if n > 1 {
        net.feed_batch(&prompt[..n - 1], 0, &mut c);
    }
    let mut hist = prompt.to_vec();
    let mut outs = Vec::new();
    for _ in 0..steps {
        let (tok, pos) = (hist[hist.len() - 1], hist.len() - 1);
        let o = match wide_head(i, &hist, mask) {
            RowHead::Argmax => RowOut::Pick(net.forward_argmax(tok, pos, &mut c)),
            RowHead::Sample {
                spec, mask: None, ..
            } => RowOut::Cands(net.forward_cands(tok, pos, &mut c, &spec, &hist)),
            RowHead::Sample {
                spec,
                mask: Some(m),
                ..
            } => RowOut::Cands(net.forward_cands_masked(tok, pos, &mut c, &spec, &hist, m)),
        };
        outs.push(out_bits(&o));
        hist.push(wide_next(&o));
    }
    let kv = image(net, &c.c, hist.len() - 1);
    (outs, hist, kv)
}

/// One pool of `slots` slots, every request in slot
/// `slot_of[i]`, each step's rows in `order`: fed, `steps` steps of every
/// row at once; every result, token and KV byte == `refs`; steps captured
/// iff `capture` (graphs on, every MoE layer resident). Each step's results
/// (request order).
#[allow(clippy::too_many_arguments)]
fn wide_run(
    net: &MoeQwen3,
    capture: bool,
    slots: usize,
    slot_of: &[usize],
    order: &[usize],
    prompts: &[Vec<u32>],
    masks: &[TokenMask],
    refs: &[WideRef],
    steps: usize,
    what: &str,
) -> Vec<Vec<Vec<(u32, u32)>>> {
    // A pass's batch is the slot's context at most: a slot of at least
    // `slots` positions (each holds one page here, `slots` pages in all).
    let ctx = slots.max(PAGE).next_multiple_of(PAGE);
    let mut p = net
        .new_pool_with(slots, ctx, slots, Some(slots as u64))
        .unwrap();
    for (i, pr) in prompts.iter().enumerate() {
        net.feed_slot(&mut p, slot_of[i], &pr[..pr.len() - 1], 0)
            .unwrap();
    }
    let mut hist = prompts.to_vec();
    let mut got = vec![Vec::new(); prompts.len()];
    for k in 0..steps {
        let rows: Vec<SeqRow> = (order.iter())
            .map(|&i| {
                let h = &hist[i];
                SeqRow {
                    token: h[h.len() - 1],
                    pos: h.len() - 1,
                    slot: slot_of[i],
                    head: wide_head(i, h, &masks[i]),
                }
            })
            .collect();
        let outs = pstep(net, &mut p, &rows).unwrap();
        for (&i, o) in order.iter().zip(outs) {
            assert_eq!(out_bits(&o), refs[i].0[k], "{what}: request {i} step {k}");
            got[i].push(out_bits(&o));
            hist[i].push(wide_next(&o));
        }
    }
    for (i, h) in hist.iter().enumerate() {
        assert_eq!(*h, refs[i].1, "{what}: request {i}'s tokens");
        assert!(
            slot_image(net, &p, slot_of[i], h.len() - 1) == refs[i].2,
            "{what}: request {i}'s KV bytes"
        );
    }
    #[cfg(debug_assertions)]
    net.check_pages(&p);
    let held = p.p.graphs_held();
    assert_eq!(held > 0, capture, "{what}: {held} graphs");
    got
}

/// A wide step: `slots` requests (1 to 3 prompt tokens, every head of
/// `wide_head`) stepping all at once, 3 steps, at every placement; alone on
/// a cache of the net's context (1024, not a slot's 64 / 192). A pool with every
/// request in slot i, rows in request order, graphs on (all resident:
/// captured) == alone; a second with the slots and the row order reversed,
/// graphs off == alone (so == the first).
fn wide_step(g: &Gpu, src: &Src, slots: usize) {
    let Some(m0) = (src.load)() else {
        return;
    };
    let km = Kernels::module_for(g, &m0).unwrap();
    let mm = Kernels::moe_module_for(g, &m0).unwrap();
    let (net_ctx, steps) = (1024usize, 3usize);
    let (prompts, masks, refs) = {
        let mr = (src.load)().unwrap();
        let net = net_at(g, &km, &mm, &mr, net_ctx, CacheKv::F16, GpuExperts::N(0));
        let v = net.vocab();
        let prompts: Vec<Vec<u32>> = (0..slots)
            .map(|i| ids(1 + i % 3, 500 + i as u32, v))
            .collect();
        let masks: Vec<TokenMask> = (0..slots)
            .map(|i| TokenMask::from_ids(v, &[((i * 7 + 3) % v) as u32, ((i * 13 + 5) % v) as u32]))
            .collect();
        let refs: Vec<_> = (0..slots)
            .map(|i| wide_solo(&net, net_ctx, i, &prompts[i], &masks[i], steps))
            .collect();
        (prompts, masks, refs)
    };
    let fwd: Vec<usize> = (0..slots).collect();
    let rev: Vec<usize> = (0..slots).rev().collect();
    for want in placements(src, &m0) {
        let m = (src.load)().unwrap();
        let mut net = net_at(g, &km, &mm, &m, net_ctx, CacheKv::F16, want);
        let what = format!("{} {slots} rows", check_placement(g, src, &net, &m, want));
        let all = all_resident(&net, &m);
        net.gpu.graphs = true;
        let a = wide_run(
            &net, all, slots, &fwd, &fwd, &prompts, &masks, &refs, steps, &what,
        );
        net.gpu.graphs = false;
        let b = wide_run(
            &net, false, slots, &rev, &rev, &prompts, &masks, &refs, steps, &what,
        );
        assert!(a == b, "{what}: reversed");
        eprintln!("{what}: a wide step == alone");
    }
}

/// Wide steps (more rows than any other pool test): the gpt-oss top-3
/// fixture's 64 rows put ~48 pairs on each of its 4 experts (> MX_BN, 32,
/// the MXFP4 tile), the qwen3moe fixture's 160 ~80 (> MOE_BN, 64): an
/// expert's tiles mix rows of many sequences; the head runs in HEAD_SUB
/// (16) slices.
#[test]
fn moe_pool_wide_step() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    wide_step(&g, &FIXTURES[2], 64);
    wide_step(&g, &FIXTURES[1], 160);
}

/// `BatchLm for Backend` on a MoE: the `lm.rs` arms serve will call
/// (`BackendPool::Moe`, `pool_call!`): `new_pool_paged`, `feed_slot`, a
/// request begun in its slot's view (`slot_cache`, `lend_scratch`, `Lm`'s
/// `feed_batch`, `return_scratch`, `adopt`), steps == the requests alone on
/// `MoeQwen3` directly; then the RAM tier's round trip: one slot's pages
/// out by slot (`page_out`, into `host_alloc`'s memory), another's by page
/// id (`page_out_id`, into `host_allocator` memory pinned on another thread
/// and `host_adopt`ed), both released, another slot taking pages first,
/// taken again and copied back (`page_in`): the same slot images, and the
/// next steps == alone. The gpt-oss top-3 fixture, every placement.
#[test]
fn moe_pool_backend() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    use crate::lm::{Backend, BackendPool, Device, Inner, Placing};
    let src = FIXTURES[2];
    let m0 = (src.load)().unwrap();
    let km = Kernels::module_for(&g, &m0).unwrap();
    let mm = Kernels::moe_module_for(&g, &m0).unwrap();
    let (ctx, steps) = (320usize, 6usize);
    let (prompts, refs) = {
        let mr = (src.load)().unwrap();
        let net = net_at(&g, &km, &mm, &mr, 1024, CacheKv::F16, GpuExperts::N(0));
        let v = net.vocab();
        let prompts: Vec<Vec<u32>> = ([200usize, 75, 131].iter().enumerate())
            .map(|(i, &n)| ids(n, 60 + i as u32, v))
            .collect();
        let refs: Vec<Solo> = (prompts.iter())
            .map(|p| solo(&net, 1024, p, Kind::Greedy, steps + 2))
            .collect();
        (prompts, refs)
    };
    fn moe(p: &BackendPool) -> &MoePool<'static> {
        match p {
            BackendPool::Moe(p) => p,
            _ => panic!("not a MoE pool"),
        }
    }
    for want in placements(&src, &m0) {
        let m = (src.load)().unwrap();
        let pl = Placing {
            gpu_experts: Some(want),
            ..Placing::of(1024)
        };
        let b = Backend::new_capped(&m, Device::Cuda, 1024, None, KvType::F16, false, pl).unwrap();
        let Inner::Moe(net) = &b.0 else {
            panic!("not the MoE backend")
        };
        let what = format!("Backend {}", check_placement(&g, &src, net, &m, want));
        let mut pool = b
            .new_pool_paged(3, ctx, 3 * ctx.div_ceil(PAGE) + 2)
            .unwrap();
        for i in [0, 1] {
            let n = prompts[i].len();
            b.feed_slot(&mut pool, i, &prompts[i][..n - 1], 0).unwrap();
        }
        let n2 = prompts[2].len();
        assert_eq!(b.reserve(&mut pool, 2, n2), Ok(0), "{what}");
        let mut view = b.slot_cache(&pool, 2).unwrap();
        b.lend_scratch(&mut pool, &mut view).unwrap();
        b.feed_batch(&prompts[2][..n2 - 1], 0, &mut view);
        b.return_scratch(&mut pool, &mut view).unwrap();
        b.adopt(&mut pool, 2, &view, n2 - 1).unwrap();
        let mut hist = prompts.clone();
        let step = |pool: &mut BackendPool, hist: &mut [Vec<u32>], k: usize| {
            let rows: Vec<SeqRow> = [2usize, 0, 1]
                .iter()
                .map(|&i| SeqRow {
                    token: hist[i][hist[i].len() - 1],
                    pos: hist[i].len() - 1,
                    slot: i,
                    head: RowHead::Argmax,
                })
                .collect();
            let outs = BatchLm::step(&b, pool, &rows).unwrap();
            for (&i, o) in [2usize, 0, 1].iter().zip(outs) {
                assert_eq!(o, refs[i].outs[k], "{what}: request {i} step {k}");
                let RowOut::Pick(t) = o else { unreachable!() };
                hist[i].push(t);
            }
        };
        for k in 0..steps {
            step(&mut pool, &mut hist, k);
        }
        // The RAM tier's round trip.
        let pb = b.page_bytes(&pool).expect("a MoE pool's page image");
        let pages0 = b.slot_pages(&pool, 0).len();
        let ids1 = b.slot_pages(&pool, 1);
        let img0 = slot_image(net, moe(&pool), 0, pages0 * PAGE);
        let img1 = slot_image(net, moe(&pool), 1, ids1.len() * PAGE);
        let mut h0 = b.host_alloc(pb * pages0).unwrap();
        for pg in 0..pages0 {
            b.page_out(&pool, 0, pg, &mut h0, pb * pg).unwrap();
        }
        let al = b.host_allocator().expect("page-locked memory");
        let len = pb * ids1.len();
        let addr = std::thread::spawn(move || al.alloc(len))
            .join()
            .unwrap()
            .unwrap();
        // SAFETY: a live allocation of `len` bytes of this backend's
        // context, adopted once, written (`page_out_id`) before it's read.
        let mut h1 = unsafe { b.host_adopt(addr, len) };
        for (k, &id) in ids1.iter().enumerate() {
            b.page_out_id(&pool, id, &mut h1, pb * k).unwrap();
        }
        b.release(&mut pool, 0, 0).unwrap();
        b.release(&mut pool, 1, 0).unwrap();
        // Slot 2 takes freed pages first: theirs come back elsewhere.
        let n = hist[2].len() + 2 * PAGE;
        assert_eq!(b.reserve(&mut pool, 2, n.min(ctx)), Ok(0), "{what}");
        assert_eq!(b.reserve(&mut pool, 0, pages0 * PAGE), Ok(0), "{what}");
        assert_eq!(b.reserve(&mut pool, 1, ids1.len() * PAGE), Ok(0), "{what}");
        assert_ne!(b.slot_pages(&pool, 1), ids1, "{what}: other pages");
        for pg in 0..pages0 {
            b.page_in(&pool, 0, pg, &mut h0, pb * pg).unwrap();
        }
        for k in 0..ids1.len() {
            b.page_in(&pool, 1, k, &mut h1, pb * k).unwrap();
        }
        assert!(
            slot_image(net, moe(&pool), 0, pages0 * PAGE) == img0,
            "{what}: slot 0's pages out and back"
        );
        assert!(
            slot_image(net, moe(&pool), 1, ids1.len() * PAGE) == img1,
            "{what}: slot 1's pages out by id and back"
        );
        for k in steps..steps + 2 {
            step(&mut pool, &mut hist, k);
        }
        for i in 0..3 {
            assert_eq!(hist[i], refs[i].hist, "{what}: request {i}'s tokens");
            let n = hist[i].len() - 1;
            assert!(
                slot_image(net, moe(&pool), i, n) == refs[i].kv,
                "{what}: request {i}'s KV"
            );
        }
        #[cfg(debug_assertions)]
        b.check_pages(&pool);
        eprintln!("{what}: Backend's MoE pool == alone");
    }
}

/// `m`'s MoE net on `g` with a `ctx` cache's (f16) context, `want` layers'
/// experts placed after `pool` (`MoeQwen3::new_placed`).
fn placed<'m, 'g>(
    g: &'g Gpu,
    km: &'g Module<'g>,
    mm: &'g Module<'g>,
    m: &'m Model,
    ctx: usize,
    want: GpuExperts,
    pool: Option<PoolAsk>,
) -> MoeQwen3<'m, 'g> {
    MoeQwen3::new_placed(g, km, mm, m, ctx, CacheKv::F16, false, true, want, pool).unwrap()
}

/// The pool `moe_place_reserves_the_pool` asks for: about half of `free`
/// in pages of `page` bytes, over slots of `ctx` positions, at least 4 and
/// as many as hold every page asked for (`PoolAsk::pages_at` caps the ask
/// at a page per position per slot). A fixed 4 didn't (#291's new-rel
/// gate): the pruned 30B-A3B's pages are 384 KiB (3 layers), half of ~9.7
/// GiB is 13221 of them, 4 slots of 32768 hold 2048, and the test asserted
/// its own setup instead of the placement.
fn half_free_ask(free: usize, page: usize, ctx: usize) -> PoolAsk {
    let pages = free / 2 / page.max(1);
    let per = ctx.div_ceil(crate::kvsave::PAGE);
    PoolAsk {
        slots: pages.div_ceil(per).max(4),
        pages: Some(pages),
    }
}

/// `half_free_ask` is what the pool gets (`pages_at` takes every page
/// asked for) whatever the memory and the model's page: the real models'
/// F16 pages (the pruned 30B-A3B's 384 KiB, Qwen3-MOE-4x0.6B's 7 MiB,
/// gpt-oss-20b's 3 MiB), a fixture-sized one, from 1 to 80 GiB free. CPU
/// only: it catches the setup `moe_place_reserves_the_pool` runs on a GPU
/// where its models are (a fixed 4 slots fails here at the pruned page).
#[test]
fn half_free_ask_under_the_cap() {
    const GIB: usize = 1 << 30;
    let page = |layers: usize, kv_dim: usize| 2 * layers * crate::kvsave::PAGE * kv_dim * 2;
    let pages = [
        page(3, 4 * 128),
        page(28, 8 * 128),
        page(24, 8 * 64),
        page(3, 64),
    ];
    assert_eq!(pages[..3], [384 << 10, 7 << 20, 3 << 20]);
    for ctx in [1024, 32768, 40960] {
        for free in [GIB, 8 * GIB, 9 * GIB + 700 * (1 << 20), 22 * GIB, 80 * GIB] {
            for page in pages {
                let a = half_free_ask(free, page, ctx);
                let want = free / 2 / page;
                assert_eq!(a.pages, Some(want));
                assert_eq!(
                    a.pages_at(ctx),
                    want,
                    "{free} free, {page} B pages, ctx {ctx}"
                );
                assert!(a.slots >= 4);
                // No more slots than the pages need (or 4).
                let per = ctx.div_ceil(crate::kvsave::PAGE);
                assert!(a.slots == 4 || (a.slots - 1) * per < want, "{a:?}");
            }
        }
    }
}

/// `place_resident` with a serving pool's ask (M3a PR B: `axon serve
/// --parallel N`): the pool's pages first, then the experts.
/// - An ask of about half the free memory (`half_free_ask`: over as many
///   slots as hold it, 4 at least): `auto` places at most what it
///   places without one, and the pool asked for, made as serve makes it
///   (`new_pool_with`, a slot view: both scratches), fits beside the
///   experts placed; where that pool doesn't fit after the experts placed
///   without the ask, fewer layers are resident with it.
/// - The default ask (one context's pages, `PoolAsk::pages_at`): within
///   two layers of what one cache of the context leaves room for (main's
///   rule), and its pool fits.
///
/// Real models (a fixture's experts are a few KiB): gpt-oss-20b, and the
/// pruned 30B-A3B where its twins run (sm_80+).
#[test]
fn moe_place_reserves_the_pool() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let (slots, ctx) = (4usize, 32768usize);
    for src in [MODELS[2], MODELS[0]] {
        if !twins(&g, &src) {
            eprintln!("{}: no resident experts on this GPU", src.name);
            continue;
        }
        let Some(m0) = (src.load)() else {
            continue;
        };
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        // Whether serve's pool of `slots` slots and `pages` pages and its
        // view fit beside `net`.
        let fits = |net: &MoeQwen3, slots: usize, pages: usize| {
            let p = net.new_pool_with(slots, ctx, pages, None);
            p.and_then(|p| net.slot_cache(&p, 0).map(|_| ())).is_ok()
        };
        let (free0, page) = {
            let m = (src.load)().unwrap();
            let net = placed(&g, &km, &mm, &m, ctx, GpuExperts::N(0), None);
            let free = g.info().unwrap().free_bytes as usize;
            (free, net.gpu_net().page_bytes(CacheKv::F16))
        };
        let big = half_free_ask(free0, page, ctx);
        let pages = big.pages_at(ctx);
        assert_eq!(
            Some(pages),
            big.pages,
            "{}: the ask under the cap",
            src.name
        );
        let (r_a, fits_a) = {
            let m = (src.load)().unwrap();
            let net = placed(&g, &km, &mm, &m, ctx, GpuExperts::Auto, None);
            (net.resident_layers(), fits(&net, big.slots, pages))
        };
        let r_b = {
            let m = (src.load)().unwrap();
            let net = placed(&g, &km, &mm, &m, ctx, GpuExperts::Auto, Some(big));
            assert!(
                fits(&net, big.slots, pages),
                "{}: the pool asked for",
                src.name
            );
            net.resident_layers()
        };
        let def = PoolAsk { slots, pages: None };
        let r_d = {
            let m = (src.load)().unwrap();
            let net = placed(&g, &km, &mm, &m, ctx, GpuExperts::Auto, Some(def));
            assert!(
                fits(&net, slots, def.pages_at(ctx)),
                "{}: one context's pool",
                src.name
            );
            net.resident_layers()
        };
        eprintln!(
            "{}: {pages} pages ({:.2} GiB of {:.2} free, {} slots): {} layers resident beside \
             them, {} without the ask (its pool fits after them: {fits_a}); one context's pages: {}",
            src.name,
            (pages * page) as f64 / (1u64 << 30) as f64,
            free0 as f64 / (1u64 << 30) as f64,
            big.slots,
            r_b.len(),
            r_a.len(),
            r_d.len()
        );
        assert!(!r_a.is_empty(), "{}: auto placed nothing", src.name);
        assert!(r_b.len() <= r_a.len(), "{}", src.name);
        if !fits_a {
            assert!(
                r_b.len() < r_a.len(),
                "{}: the ask moved no layer",
                src.name
            );
        }
        assert!(
            r_d.len() <= r_a.len() + 1 && r_d.len() + 2 >= r_a.len(),
            "{}: one context's pages: {} layers, one cache: {}",
            src.name,
            r_d.len(),
            r_a.len()
        );
    }
}
