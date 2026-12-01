//! The MoE cache image (kvsave; `MoeQwen3`'s `KvIo`): what `chat --session`
//! and `serve --cache-ram` save and restore on qwen3moe, gpt-oss and
//! deepseek2 (MLA). On the synthetic fixtures (any GPU the backends run
//! on) and the real test models where they are:
//! - the image is the tokens' function: a cache fed in odd passes and one
//!   decoded token by token have the same image, byte for byte (so a
//!   restore equals a fresh prefill);
//! - a cache loaded from it, wholly or from a page on (as the RAM tier
//!   restores, the rows below its own), holds the same bytes and continues
//!   as the unbroken cache: the next logits and a greedy continuation, bit
//!   for bit;
//! - at another placement too: an image saved with no experts resident
//!   restores into a net with resident layers (the twins give the CPU
//!   experts' bits), and both nets' identities are equal;
//! - the identity names what makes the bits beyond the GPU half's module:
//!   the router module and the CPU experts' numerics. A file saved under
//!   another of either loads no bytes (`Session::load` refuses: the chat
//!   prefills its tokens again).

use super::*;
use crate::cuda::Kernels;
use crate::cuda::qwen2::experts::GpuExperts;
use crate::kvsave::{KvIo, PAGE, Session};
use crate::lm::Lm;
use crate::model::deepseek2_tests::{FX, Opt, ds2_fixture};
use crate::model::gptoss_tests::oss_fixture_dims;
use serde_json::{Value, json};

/// `m`'s MoE net on `g` with a `ctx` cache of type `kv` and `want` layers'
/// experts resident.
#[allow(clippy::too_many_arguments)]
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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Token ids < v, spread.
fn ids_for(n: usize, v: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|i| ((i + 5) * 2_654_435_761 % 150_000 % v as u64) as u32)
        .collect()
}

/// `c`'s image of positions lo..hi (`row_bytes` a position).
fn image(net: &MoeQwen3, c: &MoeCache, lo: usize, hi: usize) -> Vec<u8> {
    let mut v = Vec::new();
    net.kv_save(c, lo, hi, &mut v).unwrap();
    assert_eq!(v.len(), (hi - lo) * row_bytes(net, c), "image length");
    v
}

fn row_bytes(net: &MoeQwen3, c: &MoeCache) -> usize {
    net.kv_ident(c).expect("a MoE cache has an image")["row_bytes"]
        .as_u64()
        .unwrap() as usize
}

/// The logits of `last` fed at `pos`, then of `steps` greedy steps, as bits.
fn go_on<'g>(
    net: &MoeQwen3<'_, 'g>,
    c: &mut MoeCache<'g>,
    last: u32,
    pos: usize,
    steps: usize,
) -> Vec<Vec<u32>> {
    let mut l = net.forward(last, pos, c);
    let mut out = vec![bits(&l)];
    for i in 0..steps {
        l = net.forward(crate::argmax(&l), pos + 1 + i, c);
        out.push(bits(&l));
    }
    out
}

/// The image's contract for `ids` (more than a page): saved by `from`
/// (decoded one by one: the unbroken cache), restored into caches of `to`
/// (the same model; maybe another placement). The image is
/// `row` bytes a position. Returns the image of ids[..n - 1].
fn contract<'g>(
    from: &MoeQwen3<'_, 'g>,
    to: &MoeQwen3<'_, 'g>,
    ids: &[u32],
    steps: usize,
    row: usize,
    what: &str,
) -> Vec<u8> {
    let n = ids.len();
    // Rows a restore brings: all but the last prompt token, which is fed
    // (its logits), as the tier and chat do.
    let h = n - 1;
    assert!(h > PAGE + 1, "{what}: past a page");
    let ctx = n + steps + 1;
    let mut a = from.new_cache(ctx);
    for (p, &t) in ids[..h].iter().enumerate() {
        from.forward(t, p, &mut a);
    }
    let img = image(from, &a, 0, h);
    assert_eq!(row_bytes(from, &a), row, "{what}: row bytes");
    assert!(img.iter().any(|&b| b != 0), "{what}: an empty image");
    let want = go_on(from, &mut a, ids[h], h, steps);
    // A fresh prefill of the same tokens in odd passes: the same bytes.
    let mut b = from.new_cache(ctx);
    let mut s = 0;
    for &k in [1usize, 7, 13, 2, 33].iter().cycle() {
        if s == h {
            break;
        }
        let k = k.min(h - s);
        from.feed_batch(&ids[s..s + k], s, &mut b);
        s += k;
    }
    assert!(
        image(from, &b, 0, h) == img,
        "{what}: fed in passes vs decoded: the images differ"
    );
    // Restored whole into a new cache of `to`.
    let mut c = to.new_cache(ctx);
    to.kv_load(&mut c, 0, h, &mut &img[..]).unwrap();
    assert!(image(to, &c, 0, h) == img, "{what}: restored whole: image");
    assert_eq!(
        go_on(to, &mut c, ids[h], h, steps),
        want,
        "{what}: restored whole: the continuation"
    );
    // From a page on, as the tier restores: the rows below are the
    // cache's own (prefilled here), the rest come from the image.
    let mut d = to.new_cache(ctx);
    to.feed_batch(&ids[..PAGE], 0, &mut d);
    to.kv_load(&mut d, PAGE, h, &mut &img[PAGE * row..])
        .unwrap();
    assert!(
        image(to, &d, 0, h) == img,
        "{what}: restored from {PAGE}: image"
    );
    assert_eq!(
        go_on(to, &mut d, ids[h], h, steps),
        want,
        "{what}: restored from {PAGE}: the continuation"
    );
    // Placement isn't in the identity: one net's file restores in the other.
    assert_eq!(
        from.kv_ident(&a),
        to.kv_ident(&c),
        "{what}: the identity across placements"
    );
    img
}

/// The identity's own fields: the backend, the router module (not the GPU
/// half's), the CPU experts' numerics as the fingerprint says them, and a
/// file saved under it loads its bytes; under another router module, CPU
/// numerics or GPU module it loads none (`Session::load` refuses, naming
/// the field).
fn identity_fields(net: &MoeQwen3, mm: &Module, ids: &[u32], what: &str) {
    let mut c = net.new_cache(ids.len() + 1);
    net.feed_batch(ids, 0, &mut c);
    let id = net.kv_ident(&c).unwrap();
    assert_eq!(id["backend"], json!("cuda+cpu experts"), "{what}: {id}");
    let router = crate::cuda::numerics_tag(net.dev, mm.src_hash()).unwrap();
    assert_eq!(id["router"], json!(router), "{what}: {id}");
    assert_ne!(
        id["numerics"].as_str().unwrap().split(" host ").next(),
        Some(router.as_str()),
        "{what}: the router module is the GPU half's: {id}"
    );
    assert_eq!(id["cpu"], json!(crate::identity::cpu()), "{what}: {id}");
    assert!(id["cpu"].as_str().unwrap().contains("r8"), "{what}: {id}");
    let model = json!({"model": "fixture"});
    let full = crate::kvsave::identity(&model, Some(id.clone())).unwrap();
    let path = std::env::temp_dir().join(format!(
        "axon-moe-kv-{}-{}.axkv",
        std::process::id(),
        what.replace(' ', "-")
    ));
    let _ = std::fs::remove_file(&path);
    let n = ids.len();
    let state = json!({"what": what});
    Session::new(path.clone(), model.clone())
        .save(
            Some(&full),
            ids,
            &mut |lo, hi, w| net.kv_save(&c, lo, hi, w),
            &state,
        )
        .unwrap();
    let load = |under: &Value| -> std::io::Result<Vec<u8>> {
        let mut s = Session::new(path.clone(), model.clone());
        let l = s.read(Some(under))?.expect("the file");
        let mut d = net.new_cache(n + 1);
        s.load(&l, ids, &mut |lo, hi, r| net.kv_load(&mut d, lo, hi, r))?;
        Ok(image(net, &d, 0, n))
    };
    assert!(
        load(&full).unwrap() == image(net, &c, 0, n),
        "{what}: the file's bytes"
    );
    for (field, other) in [
        ("router", json!("kernels 0 sm_0 hopper -")),
        ("cpu", json!("x86_64 no fma, per-row")),
        ("numerics", json!("kernels 0 sm_0 hopper - host 0")),
    ] {
        let mut x = full.clone();
        x[field] = other;
        let e = load(&x).expect_err(&format!("{what}: loaded under another {field}"));
        assert!(
            e.to_string().contains(field),
            "{what}: another {field}: {e}"
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// The GPU when the resident experts' twins run there (sm_80+ for the r8
/// types; gpt-oss's MXFP4 needs dp4a only, sm_61+).
fn twins_run(g: &Gpu, mxfp4: bool) -> bool {
    let cc = g.info().unwrap().cc;
    let ok = match mxfp4 {
        true => experts::twin_gemm_ok_for(cc, crate::quant::MXFP4).is_ok(),
        false => experts::twin_gemm_ok(cc).is_ok(),
    };
    if !ok {
        eprintln!("SKIPPED: resident experts on cc {cc:?}: the placement half");
    }
    ok
}

/// qwen3moe's fixture (f16 and q8 KV): the contract with no experts
/// resident, then from none to every layer resident.
#[test]
fn moe_image_qwen3moe_fixture() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let fx = || crate::model::tests::dense_fixture("qwen3moe", crate::quant::Q8_0).0;
    let m0 = fx();
    let km = Kernels::module_for(&g, &m0).unwrap();
    let mm = Kernels::moe_module_for(&g, &m0).unwrap();
    let n_moe = expert_layers(&m0).len();
    let ids = ids_for(100, 50);
    for (kv, row) in [
        // 2 layers x K, V x 2 kv heads x 64 (f16; q8: the int8 rows and a
        // scale per head row).
        (CacheKv::F16, 2 * 2 * 128 * 2),
        (CacheKv::Q8 { group: 0 }, 2 * 2 * (128 + 2 * 4)),
    ] {
        let (ma, mb) = (fx(), fx());
        let a = net_at(&g, &km, &mm, &ma, 160, kv, GpuExperts::N(0));
        let what = format!("qwen3moe fixture {kv:?}");
        contract(&a, &a, &ids, 8, row, &what);
        identity_fields(&a, &mm, &ids, &what);
        if twins_run(&g, false) {
            let b = net_at(&g, &km, &mm, &mb, 160, kv, GpuExperts::N(n_moe));
            assert_eq!(b.resident_layers().len(), n_moe, "{}", b.describe(160));
            contract(
                &a,
                &b,
                &ids,
                8,
                row,
                &format!("{what}, none -> all resident"),
            );
            contract(
                &b,
                &a,
                &ids,
                8,
                row,
                &format!("{what}, all resident -> none"),
            );
        }
    }
}

/// gpt-oss's fixture (windowed layers with sinks, the biased router, MXFP4
/// experts): the contract with no experts resident, then from none to every
/// layer resident.
#[test]
fn moe_image_gptoss_fixture() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let fx = || oss_fixture_dims(super::oss_tests::GPU_OSS, |_| {}, |_| {});
    let m0 = fx();
    let km = Kernels::module_for(&g, &m0).unwrap();
    let mm = Kernels::moe_module_for(&g, &m0).unwrap();
    let n_moe = expert_layers(&m0).len();
    let v = super::oss_tests::GPU_OSS.8;
    let ids = ids_for(100, v);
    let (ma, mb) = (fx(), fx());
    let a = net_at(&g, &km, &mm, &ma, 160, CacheKv::F16, GpuExperts::N(0));
    // Its rows: every layer's K and V (the windowed ones too: all positions).
    let c = a.new_cache(8);
    let (l, kvd, _) = a.kv_shape();
    let row = 2 * l * kvd * 2;
    assert_eq!(row_bytes(&a, &c), row);
    drop(c);
    contract(&a, &a, &ids, 8, row, "gpt-oss fixture");
    identity_fields(&a, &mm, &ids, "gpt-oss fixture");
    if twins_run(&g, true) {
        let b = net_at(&g, &km, &mm, &mb, 160, CacheKv::F16, GpuExperts::N(n_moe));
        assert_eq!(b.resident_layers().len(), n_moe, "{}", b.describe(160));
        contract(
            &a,
            &b,
            &ids,
            8,
            row,
            "gpt-oss fixture, none -> all resident",
        );
        contract(
            &b,
            &a,
            &ids,
            8,
            row,
            "gpt-oss fixture, all resident -> none",
        );
    }
}

/// deepseek2's fixture (every option: q_lora, YaRN): its MLA cache (one
/// array of latent rows a layer) images too, through the MoE net that runs
/// mla.cu; the GPU half alone still refuses (#159: its identity can't name
/// mla.cu). With and without resident experts.
#[test]
fn moe_image_deepseek2_fixture() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    let km = Kernels::module(&g).unwrap();
    let ml = Kernels::mla_module(&g).unwrap();
    for (q_lora, yarn) in [(false, false), (true, false), (false, true), (true, true)] {
        let o = Opt { q_lora, yarn };
        let fx = || ds2_fixture(o, crate::quant::Q8_0).0;
        let m0 = fx();
        let n_moe = expert_layers(&m0).len();
        let (ma, mb) = (fx(), fx());
        let a = net_at(&g, &km, &ml, &ma, 160, CacheKv::F16, GpuExperts::N(0));
        let what = format!("deepseek2 fixture {o:?}");
        let c = a.new_cache(8);
        assert!(
            KvIo::kv_ident(a.gpu_net(), &c.c).is_none(),
            "{what}: the GPU half alone must refuse"
        );
        let id = a.kv_ident(&c).unwrap();
        assert_eq!(id["attn"], json!("mla"), "{what}: {id}");
        assert_eq!(id["layers"], json!(FX.nl), "{what}: {id}");
        assert_eq!(id["kv_dim"], json!(FX.lat + FX.rope), "{what}: {id}");
        drop(c);
        let ids = ids_for(100, FX.vocab);
        let row = FX.nl * (FX.lat + FX.rope) * 2;
        contract(&a, &a, &ids, 8, row, &what);
        identity_fields(&a, &ml, &ids, &what);
        if twins_run(&g, false) && n_moe > 0 {
            let b = net_at(&g, &km, &ml, &mb, 160, CacheKv::F16, GpuExperts::N(n_moe));
            assert_eq!(b.resident_layers().len(), n_moe, "{}", b.describe(160));
            contract(
                &a,
                &b,
                &ids,
                8,
                row,
                &format!("{what}, none -> all resident"),
            );
        }
    }
}

/// The real test models where they are, each loaded afresh per net
/// (mapped, as the product does): Qwen3-30B-A3B's shapes (the pruned
/// 3-layer file: 128 experts, top-8, 4 kv heads x 128), Qwen3-MOE-4x0.6B,
/// gpt-oss-20b and, opt-in (AXON_TEST_DS2: > 8 GB of RAM), Moonlight
/// (deepseek2). The contract at no experts resident, then from none to
/// `auto` (as many layers as fit after the cache).
#[test]
fn moe_image_models() {
    let Some(g) = crate::testutil::gpu() else {
        return;
    };
    type Load = fn() -> Option<Model>;
    let models: [(&str, Load, bool); 4] = [
        (
            "qwen3moe 30B-A3B pruned",
            || crate::testutil::moe_model(false),
            false,
        ),
        (
            "qwen3moe 4x0.6B",
            || crate::testutil::moe_model(true),
            false,
        ),
        ("gpt-oss-20b", crate::testutil::gptoss_model, true),
        ("moonlight", crate::testutil::ds2_model, false),
    ];
    for (what, load, mxfp4) in models {
        let Some(m0) = load() else {
            continue;
        };
        let km = Kernels::module_for(&g, &m0).unwrap();
        let mm = Kernels::moe_module_for(&g, &m0).unwrap();
        let ctx = 200;
        let a = net_at(&g, &km, &mm, &m0, ctx, CacheKv::F16, GpuExperts::N(0));
        let ids = ids_for(150, a.vocab().min(100_000));
        let c = a.new_cache(8);
        let row = row_bytes(&a, &c);
        drop(c);
        contract(&a, &a, &ids, 16, row, what);
        identity_fields(&a, &mm, &ids[..70], what);
        if twins_run(&g, mxfp4) {
            let Some(m1) = load() else {
                continue;
            };
            let b = net_at(&g, &km, &mm, &m1, ctx, CacheKv::F16, GpuExperts::Auto);
            eprintln!("{what}: {}", b.describe(ctx));
            if b.resident_layers().is_empty() {
                eprintln!("SKIPPED: {what}: no layer resident at auto");
                continue;
            }
            contract(&a, &b, &ids, 16, row, &format!("{what}, none -> auto"));
        }
    }
}
