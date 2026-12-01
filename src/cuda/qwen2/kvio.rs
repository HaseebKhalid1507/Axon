//! A cache's rows to and from host memory (kvsave): the bytes of
//! positions lo..hi in the image layout of `crate::kvsave` (64-position
//! pages; per page, per region, every layer's K then V rows), staged
//! through page-locked memory (two halves the `Gpu` keeps, `stage_half`),
//! one strided copy (`cuMemcpy2DAsync`) per region per page. Nothing numeric
//! runs: a restored cache holds the bytes the saved one did, so it
//! continues bit for bit.

use super::*;
use crate::cuda::StageBuf;
use crate::kvsave::{PAGE, segments};
use std::io::{self, Read, Write};

/// Most bytes of one round: what one half of the GPU's kept staging holds
/// (`Gpu::stage_half`; more if a single page is bigger).
const STAGE: usize = 16 << 20;

/// A cache's rows in device memory: `kv` holds, per region, `2 * nl`
/// arrays of `max_ctx` rows (`CudaCache::kv`'s layout); `base` is the
/// row a sequence starts at (a pool slot's `slot * ctx`), and `len` its
/// positions (a slot's ctx: its rows end there, the next slot's begin).
/// Paged (`tab`, a sequence's page list): position t is at row
/// `tab[t / PAGE] * PAGE + t % PAGE` (base 0), a page's rows contiguous in
/// each array as before.
pub(crate) struct Rows<'a, 'g> {
    pub kv: &'a DevBuf<'g>,
    pub max_ctx: usize,
    pub base: usize,
    pub len: usize,
    pub tab: Option<Vec<u32>>,
    /// Bytes per row of each region.
    pub regions: Vec<usize>,
    pub arrays: usize,
}

impl Rows<'_, '_> {
    /// Image bytes of one position.
    pub fn row_bytes(&self) -> usize {
        self.arrays * self.regions.iter().sum::<usize>()
    }

    /// Enqueue the copies of positions lo..hi (inside one page) between the
    /// device and `host` at `at`, in image order; `to_dev`: host to device.
    pub(crate) fn page(
        &self,
        host: &HostBuf,
        at: usize,
        lo: usize,
        hi: usize,
        to_dev: bool,
    ) -> Result<(), String> {
        let n = hi - lo;
        let first = match &self.tab {
            None => self.base + lo,
            Some(t) => t[lo / PAGE] as usize * PAGE + lo % PAGE,
        };
        let (mut img, mut reg) = (at, 0);
        for &row in &self.regions {
            let off = reg + first * row;
            let shape = (n * row, self.arrays);
            let pitch = self.max_ctx * row;
            if to_dev {
                host.copy_2d_to(img, n * row, self.kv, off, pitch, shape)?;
            } else {
                host.copy_2d_from(img, n * row, self.kv, off, pitch, shape)?;
            }
            img += self.arrays * n * row;
            reg += self.arrays * self.max_ctx * row;
        }
        Ok(())
    }

    /// Pages of lo..hi grouped into rounds of at most STAGE bytes:
    /// (first segment, end segment) index ranges, and the staging size.
    fn rounds(&self, segs: &[(usize, usize)]) -> (Vec<(usize, usize)>, usize) {
        let rb = self.row_bytes();
        let per = (STAGE / (PAGE * rb)).max(1);
        let rounds: Vec<_> = (0..segs.len())
            .step_by(per)
            .map(|i| (i, (i + per).min(segs.len())))
            .collect();
        let most = rounds
            .iter()
            .map(|&(a, b)| segs[a..b].iter().map(|s| (s.1 - s.0) * rb).sum::<usize>())
            .max()
            .unwrap_or(0);
        (rounds, most)
    }

    /// Positions lo..hi's image to `out`, staged through the GPU's kept
    /// halves (`Gpu::stage_half`): round k's device-to-host copies go into
    /// half k % 2, and the host writes round k - 1's bytes out while they
    /// run. Nothing is in flight when it returns, whatever it returns. A
    /// half stays lent from its copies until its bytes are written out, so
    /// an `out` that used this `Gpu`'s staging would get an error, not
    /// another round's bytes.
    pub fn save(&self, gpu: &Gpu, lo: usize, hi: usize, out: &mut dyn Write) -> io::Result<()> {
        self.check(lo, hi)?;
        if lo == hi {
            return Ok(());
        }
        let r = self.save_rounds(gpu, lo, hi, out);
        let settled = gpu.stage_settle().map_err(io::Error::other);
        r.and(settled)
    }

    fn save_rounds(&self, gpu: &Gpu, lo: usize, hi: usize, out: &mut dyn Write) -> io::Result<()> {
        let segs = segments(lo, hi);
        let (rounds, most) = self.rounds(&segs);
        let rb = self.row_bytes();
        // The round copied last and not written out yet: its half (lent
        // until then) and bytes.
        let mut ready: Option<(StageBuf<'_>, usize)> = None;
        for (k, (a, b)) in rounds.into_iter().enumerate() {
            let mut h = gpu.stage_half(k % 2, most).map_err(io::Error::other)?;
            let mut at = 0;
            for &(s, e) in &segs[a..b] {
                self.page(&h, at, s, e, false).map_err(io::Error::other)?;
                at += (e - s) * rb;
            }
            // The half's event after these copies: its bytes_mut waits
            // for them alone.
            h.fence().map_err(io::Error::other)?;
            if let Some((h, n)) = ready.replace((h, at)) {
                drain(h, n, out)?;
            }
        }
        if let Some((h, n)) = ready {
            drain(h, n, out)?;
        }
        Ok(())
    }

    /// Positions lo..hi from their image in `src`, staged through the GPU's
    /// kept halves: the host reads round k into half k % 2 while round
    /// k - 1's host-to-device copies run from the other. The bytes have
    /// landed when it returns, and nothing is in flight after an error
    /// either.
    pub fn load(&self, gpu: &Gpu, lo: usize, hi: usize, src: &mut dyn Read) -> io::Result<()> {
        self.check(lo, hi)?;
        if lo == hi {
            return Ok(());
        }
        let r = self.load_rounds(gpu, lo, hi, src);
        let settled = gpu.stage_settle().map_err(io::Error::other);
        r.and(settled)
    }

    fn load_rounds(&self, gpu: &Gpu, lo: usize, hi: usize, src: &mut dyn Read) -> io::Result<()> {
        let segs = segments(lo, hi);
        let (rounds, most) = self.rounds(&segs);
        let rb = self.row_bytes();
        for (k, (a, b)) in rounds.into_iter().enumerate() {
            let mut h = gpu.stage_half(k % 2, most).map_err(io::Error::other)?;
            let n: usize = segs[a..b].iter().map(|s| (s.1 - s.0) * rb).sum();
            src.read_exact(&mut h.bytes_mut().map_err(io::Error::other)?[..n])?;
            let mut at = 0;
            for &(s, e) in &segs[a..b] {
                self.page(&h, at, s, e, true).map_err(io::Error::other)?;
                at += (e - s) * rb;
            }
            // Its drop records the half's event after these copies.
        }
        Ok(())
    }

    pub(crate) fn check(&self, lo: usize, hi: usize) -> io::Result<()> {
        let rows_ok = match &self.tab {
            None => self.base + hi <= self.max_ctx,
            Some(t) => {
                hi.div_ceil(PAGE) <= t.len()
                    && t[..hi.div_ceil(PAGE)]
                        .iter()
                        .all(|&p| (p as usize + 1) * PAGE <= self.max_ctx)
            }
        };
        if lo > hi || hi > self.len || !rows_ok {
            return Err(io::Error::other(format!(
                "positions {lo}..{hi} of a {}-position sequence at row {} of a {}-row cache",
                self.len, self.base, self.max_ctx
            )));
        }
        Ok(())
    }
}

/// Write the `n` bytes of a lent half's round to `out`, once its copies
/// ran (`StageBuf::bytes_mut` waits for them).
fn drain(mut h: StageBuf<'_>, n: usize, out: &mut dyn Write) -> io::Result<()> {
    out.write_all(&h.bytes_mut().map_err(io::Error::other)?[..n])
}

impl<'g> CudaQwen2<'g> {
    /// Bytes per row of each region of a `mode` cache: the rows, then (q8)
    /// their scales (`adopt_cache`'s walk).
    pub(crate) fn kv_regions(&self, mode: CacheKv) -> Vec<usize> {
        let kvd = self.kv_dim();
        match mode {
            CacheKv::F16 => vec![kvd * 2],
            CacheKv::Q8 { group } => {
                let g = if group == 0 { self.head_dim } else { group };
                vec![kvd, kvd / g * 4]
            }
        }
    }

    /// A `mode` cache's image layout: its arrays and each region's bytes
    /// per row. Two arrays a layer (K, then V; `kv_regions`), or
    /// deepseek2's MLA cache: one a layer, its K-only latent rows
    /// (`mla_image`; f16 only, `mla::dims` refuses q8).
    fn image_layout(&self, mode: CacheKv) -> (usize, Vec<usize>) {
        match self.mla_image() {
            Some((layers, row)) => {
                debug_assert_eq!(mode, CacheKv::F16, "an MLA cache is f16");
                (layers, vec![row])
            }
            None => (2 * self.layers.len(), self.kv_regions(mode)),
        }
    }

    /// `c`'s rows (a whole cache: base 0; a slot view: its slot's, and
    /// no further; a paged pool's slot view: through its table row, read
    /// back from the device: only the pages the slot holds are its).
    pub(crate) fn cache_rows<'a>(&self, c: &'a CudaCache<'g>) -> io::Result<Rows<'a, 'g>> {
        let tab = match &c.tab {
            None => None,
            Some(t) => {
                let all: Vec<u32> = t.read().map_err(io::Error::other)?;
                let n = c.max_ctx.div_ceil(PAGE);
                let row = all
                    .get(c.tab0..(c.tab0 + n).min(all.len()))
                    .ok_or_else(|| io::Error::other("a paged cache's table past the pool's"))?;
                // A pool's slot view: the sink's entries (positions the slot
                // holds no page for) end the list.
                let sink = (c.rows / PAGE - 1) as u32;
                let held = row.iter().copied().take_while(|&p| !c.view || p != sink);
                Some(held.collect())
            }
        };
        let (arrays, regions) = self.image_layout(c.mode);
        Ok(Rows {
            kv: &c.kv,
            max_ctx: c.rows,
            base: if tab.is_some() { 0 } else { c.row0 },
            len: c.max_ctx,
            tab,
            regions,
            arrays,
        })
    }

    /// Image bytes of one position of a `c` cache.
    pub(crate) fn cache_row_bytes(&self, c: &CudaCache) -> usize {
        let (arrays, regions) = self.image_layout(c.mode);
        arrays * regions.iter().sum::<usize>()
    }

    /// The KV type `c` stores, as kvsave's identity names it.
    pub(crate) fn cache_kv_name(&self, c: &CudaCache) -> String {
        match c.mode {
            CacheKv::F16 => "f16".into(),
            CacheKv::Q8 { group } => {
                format!("q8/{}", if group == 0 { self.head_dim } else { group })
            }
        }
    }

    pub(crate) fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    /// Whether it runs the fast numerics mode's module (`Module::fast`).
    pub(crate) fn fast(&self) -> bool {
        self.fast
    }

    /// Its module's source and options hash (`Module::src_hash`).
    pub(crate) fn src_hash(&self) -> u128 {
        self.src_hash
    }

    /// Count one launch of a fast-set kernel (`#ifdef AXON_FAST` code, or a
    /// product routed to one in fast mode). Every such launch site calls it,
    /// so the fast-vs-exact gate (`cuda::qwen2::tests::numerics`) can tell
    /// a graded arm that ran a fast kernel from one that ran only exact
    /// ones. No kernel calls it yet: none exists (`numerics::fast_kernels`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn fast_launched(&self) {
        debug_assert!(self.fast, "a fast-set kernel launched from an exact module");
        self.fast_launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Fast-set kernel launches so far (`fast_launched`).
    #[cfg_attr(not(test), allow(dead_code))] // the fast-vs-exact gate reads it
    pub(crate) fn fast_launches(&self) -> u64 {
        self.fast_launches
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// (layers, kv_dim, head_dim) of the image (kvsave's `kv_shape`):
    /// deepseek2's are its MLA layers, the latent row's width (`krow`) and
    /// its RoPE width (`head_dim` there).
    pub(crate) fn kv_dims(&self) -> (usize, usize, usize) {
        match self.mla_image() {
            Some((layers, row)) => (layers, row / 2, self.head_dim),
            None => (self.layers.len(), self.kv_dim(), self.head_dim),
        }
    }

    /// `c`'s image of positions lo..hi to `out`.
    pub(crate) fn save_kv(
        &self,
        c: &CudaCache<'g>,
        lo: usize,
        hi: usize,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        if c.net != self.id {
            return Err(io::Error::other("a cache of another model"));
        }
        self.cache_rows(c)?.save(self.gpu, lo, hi, out)
    }

    /// Positions lo..hi of `c` from their image in `src`.
    pub(crate) fn load_kv(
        &self,
        c: &mut CudaCache<'g>,
        lo: usize,
        hi: usize,
        src: &mut dyn Read,
    ) -> io::Result<()> {
        if c.net != self.id {
            return Err(io::Error::other("a cache of another model"));
        }
        self.cache_rows(c)?.load(self.gpu, lo, hi, src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Median seconds of `f` over `n` runs (after one warm-up).
    fn time(gpu: &Gpu, n: usize, mut f: impl FnMut()) -> f64 {
        f();
        gpu.sync().unwrap();
        let mut t: Vec<f64> = (0..n)
            .map(|_| {
                let t0 = Instant::now();
                f();
                gpu.sync().unwrap();
                t0.elapsed().as_secs_f64()
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[n / 2]
    }

    /// Median seconds of `f` over `n` runs (after one warm-up): (to enqueue
    /// its copies, until they are done).
    fn time_enq(gpu: &Gpu, n: usize, mut f: impl FnMut()) -> (f64, f64) {
        f();
        gpu.sync().unwrap();
        let (mut e, mut t): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|_| {
                let t0 = Instant::now();
                f();
                let e = t0.elapsed().as_secs_f64();
                gpu.sync().unwrap();
                (e, t0.elapsed().as_secs_f64())
            })
            .unzip();
        e.sort_by(f64::total_cmp);
        t.sort_by(f64::total_cmp);
        (e[n / 2], t[n / 2])
    }

    /// One 1D copy of `n` bytes between `host` + `at` and `dev` + `off`
    /// (`to_dev`: host to device), enqueued on the stream.
    fn copy_1d(host: &HostBuf, to_dev: bool, at: usize, dev: &DevBuf, off: usize, n: usize) {
        assert!(
            at + n <= host.len && off + n <= dev.len,
            "1D copy out of bounds"
        );
        let g = host.gpu;
        g.bind().unwrap();
        host.pending.set(true);
        let (h, d) = (host.p as usize + at, dev.ptr + off as u64);
        // SAFETY: in bounds of both (asserted); pinned and device memory
        // outlive the copy (the caller syncs before either is dropped).
        let r = unsafe {
            if to_dev {
                (g.d.cuMemcpyHtoDAsync_v2)(d, h as *const _, n, g.stream)
            } else {
                (g.d.cuMemcpyDtoHAsync_v2)(h as *mut _, d, n, g.stream)
            }
        };
        crate::cuda::ffi::check(g.d, r, "1D copy").unwrap();
    }

    /// One 2D device-to-device copy of `height` rows of `width` bytes, row i
    /// from `src` + `off` + i * `pitch` to `dst` + `at` + i * `dpitch`.
    fn copy_2d_dd(
        src: &DevBuf,
        (off, pitch): (usize, usize),
        dst: &DevBuf,
        (at, dpitch): (usize, usize),
        (width, height): (usize, usize),
    ) {
        let end = |o: usize, p: usize| o + (height - 1) * p + width;
        assert!(
            end(off, pitch) <= src.len && end(at, dpitch) <= dst.len,
            "2D D2D out of bounds"
        );
        let g = src.gpu;
        g.bind().unwrap();
        use crate::cuda::ffi;
        let c = ffi::Memcpy2D {
            src_type: ffi::CU_MEMORYTYPE_DEVICE,
            src_dev: src.ptr + off as u64,
            src_pitch: pitch,
            dst_type: ffi::CU_MEMORYTYPE_DEVICE,
            dst_dev: dst.ptr + at as u64,
            dst_pitch: dpitch,
            width,
            height,
            ..Default::default()
        };
        // SAFETY: every row in bounds of both (asserted); both outlive it.
        let r = unsafe { (g.d.cuMemcpy2DAsync_v2)(&c, g.stream) };
        ffi::check(g.d, r, "2D D2D copy").unwrap();
    }

    /// WP2 checkpoint 1 (docs/design/kv-ram-tier-exclusive.md §5.1): other
    /// shapes for a 64-position page's copy than `Rows::page`'s one 2D copy
    /// (`arrays` rows of 64 * `row` bytes, `ctx * row` apart on the device).
    /// `host` gets the image layout (a page's arrays back to back). Per row:
    /// the time to enqueue the copies, and until they are done.
    /// - 56 x 1D: one 1D copy per array row (a loop in `Rows::page`).
    /// - 1D per page, scattered: one 3.5 MiB copy per page between a
    ///   contiguous device buffer and host slots in a stride permutation
    ///   (the RAM tier's arena slots: a session's pages aren't contiguous).
    /// - D2D: a page's rows gathered into (scattered from) a 64 MiB device
    ///   staging buffer, by one 2D copy or 56 1D copies per page, no kernel.
    /// - gather / scatter path: D2D per page and 1D per page through the
    ///   staging buffer, 18 pages a fill (everything on the one stream).
    fn copy_paths(
        g: &Gpu,
        dev: &DevBuf,
        host: &HostBuf,
        (ctx, arrays, row): (usize, usize, usize),
        tag: &str,
    ) {
        let w = 64 * row;
        let pb = w * arrays;
        let np = ctx / 64;
        let bytes = np * pb;
        let report = |what: &str, (e, s): (f64, f64), b: usize| {
            let what = format!("{what}{tag}");
            eprintln!(
                "BW {what:<34} {:8.2} ms {:7.2} GB/s  (enqueue {:7.2} ms)",
                s * 1e3,
                b as f64 / s / 1e9,
                e * 1e3
            )
        };
        let n = 7;
        // A page's array a: `a * ctx * row + p * w` on the device.
        let arr = |p: usize, a: usize| a * ctx * row + p * w;
        for to_dev in [false, true] {
            let d = if to_dev { "H2D" } else { "D2H" };
            let s = time_enq(g, n, || {
                for p in 0..np {
                    for a in 0..arrays {
                        copy_1d(host, to_dev, p * pb + a * w, dev, arr(p, a), w);
                    }
                }
            });
            report(&format!("{d} 56 x 1D per 64-pos page"), s, bytes);
            let s = time_enq(g, 31, || {
                for a in 0..arrays {
                    copy_1d(host, to_dev, a * w, dev, arr(0, a), w);
                }
            });
            report(&format!("{d} 56 x 1D, one page"), s, pb);
        }
        // Host slot of page p: a stride permutation of 0..np.
        let k = (np / 3 + 1..).find(|&k| gcd(k, np) == 1).unwrap();
        let slot = |p: usize| (p * k) % np * pb;
        for to_dev in [false, true] {
            let d = if to_dev { "H2D" } else { "D2H" };
            let s = time_enq(g, n, || {
                for p in 0..np {
                    copy_1d(host, to_dev, slot(p), dev, p * pb, pb);
                }
            });
            report(&format!("{d} 1D per page, scattered host"), s, bytes);
        }
        let stage = g.alloc(64 << 20).unwrap();
        let fill = (64 << 20) / pb;
        let st = |p: usize| p % fill * pb;
        for gather in [true, false] {
            let d = if gather { "gather" } else { "scatter" };
            let s = time_enq(g, n, || {
                for p in 0..np {
                    if gather {
                        copy_2d_dd(dev, (arr(p, 0), ctx * row), &stage, (st(p), w), (w, arrays));
                    } else {
                        copy_2d_dd(&stage, (st(p), w), dev, (arr(p, 0), ctx * row), (w, arrays));
                    }
                }
            });
            report(&format!("D2D 2D per page ({d})"), s, bytes);
            let s = time_enq(g, n, || {
                for p in 0..np {
                    for a in 0..arrays {
                        if gather {
                            dev.copy_into(arr(p, a), &stage, st(p) + a * w, w).unwrap();
                        } else {
                            stage.copy_into(st(p) + a * w, dev, arr(p, a), w).unwrap();
                        }
                    }
                }
            });
            report(&format!("D2D 56 x 1D per page ({d})"), s, bytes);
        }
        // The whole path, a fill at a time: out = gather then D2H per page
        // to its host slot; in = H2D per page from its slot, then scatter.
        for out in [true, false] {
            let path = |pages: usize| {
                for f0 in (0..pages).step_by(fill) {
                    let ps = f0..(f0 + fill).min(pages);
                    for p in ps.clone() {
                        if out {
                            copy_2d_dd(
                                dev,
                                (arr(p, 0), ctx * row),
                                &stage,
                                (st(p), w),
                                (w, arrays),
                            );
                        } else {
                            copy_1d(host, true, slot(p), &stage, st(p), pb);
                        }
                    }
                    for p in ps {
                        if out {
                            copy_1d(host, false, slot(p), &stage, st(p), pb);
                        } else {
                            copy_2d_dd(
                                &stage,
                                (st(p), w),
                                dev,
                                (arr(p, 0), ctx * row),
                                (w, arrays),
                            );
                        }
                    }
                }
            };
            let d = if out {
                "D2H gather path"
            } else {
                "H2D scatter path"
            };
            report(
                &format!("{d} (2D D2D + 1D)"),
                time_enq(g, n, || path(np)),
                bytes,
            );
            report(&format!("{d}, one page"), time_enq(g, 31, || path(1)), pb);
        }
        g.sync().unwrap();
    }

    /// The GPU's performance state, clocks and display (nvidia-smi), for
    /// the log: bella's 2D copies ran at 7.1 GB/s in some runs and at 28 in
    /// others, the same binary (docs/design/kv-ram-tier-exclusive.md §5.1).
    fn gpu_state(when: &str) {
        let q = "--query-gpu=pstate,clocks.gr,clocks.mem,clocks.video,display_active,\
                 clocks_event_reasons.active";
        match std::process::Command::new("nvidia-smi")
            .args([q, "--format=csv,noheader"])
            .output()
        {
            Ok(o) => eprintln!(
                "GPU state ({when}): {}",
                String::from_utf8_lossy(if o.status.success() {
                    &o.stdout
                } else {
                    &o.stderr
                })
                .trim()
            ),
            Err(e) => eprintln!("GPU state ({when}): nvidia-smi: {e}"),
        }
    }

    /// A one-block kernel spinning on a stream of its own until `stop` is
    /// set (or `most_ns` pass): the GPU busy, as it is while serving, for
    /// copies timed on the main stream meanwhile (`Spin`).
    const SPIN: &str = r#"
extern "C" __global__ void bw_spin(const volatile unsigned int* stop, unsigned long long most_ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (*stop == 0 && t - t0 < most_ns);
}
"#;

    /// `SPIN` running (`Spin::start`) until `stop`.
    struct Spin<'g> {
        s: crate::cuda::Stream<'g>,
        flag: DevBuf<'g>,
        _m: crate::cuda::Module<'g>,
    }

    impl<'g> Spin<'g> {
        fn start(gpu: &'g Gpu) -> Spin<'g> {
            let m = crate::cuda::Module::load(gpu, SPIN, &crate::cuda::KERNEL_OPTS)
                .unwrap()
                .0;
            let flag = gpu.alloc(4).unwrap();
            flag.write(&[0u32]).unwrap();
            let s = gpu.new_stream().unwrap();
            let k = m.function("bw_spin").unwrap();
            // SAFETY: bw_spin's two parameters; it reads flag's 4 bytes,
            // which live until `stop` has waited for it.
            let args = [flag.arg(), crate::cuda::Arg::U64(60_000_000_000)];
            unsafe { gpu.launch_on(&s, &k, (1, 1, 1), (32, 1, 1), 0, &args) }.unwrap();
            drop(k);
            // Clocks follow load with a lag.
            std::thread::sleep(std::time::Duration::from_millis(300));
            Spin { s, flag, _m: m }
        }

        /// Stop it, and wait until it has.
        fn stop(self) {
            // The main stream's copy runs beside the kernel on `s`.
            self.flag.write(&[1u32]).unwrap();
            self.s.sync().unwrap();
        }
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }

    /// `Rows`: unaligned lo..hi at a nonzero base, two regions (q8's
    /// shape), an image over STAGE (several staging rounds): the image is
    /// kvsave's layout, and a load puts back exactly those rows, nothing
    /// else.
    #[test]
    fn rows_round_trip_multi_round() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let (arrays, regions, max_ctx, base) = (48, vec![512usize, 64], 3000, 200);
        let total: usize = regions.iter().map(|r| arrays * max_ctx * r).sum();
        let src: Vec<u8> = (0..total).map(|i| (i * 131 + i / 7) as u8).collect();
        let dev = g.alloc(total).unwrap();
        dev.write(&src).unwrap();
        let rows = |kv| Rows {
            tab: None,
            kv,
            max_ctx,
            base,
            len: max_ctx - base,
            regions: regions.clone(),
            arrays,
        };
        let (lo, hi) = (37, 2750);
        let r = rows(&dev);
        assert!((hi - lo) * r.row_bytes() > STAGE, "more than one round");
        let mut img = Vec::new();
        r.save(&g, lo, hi, &mut img).unwrap();
        // Each region's (offset, row), for the reference walks.
        let regs: Vec<(usize, usize)> = regions
            .iter()
            .scan(0, |off, &row| {
                let o = *off;
                *off += arrays * max_ctx * row;
                Some((o, row))
            })
            .collect();
        let mut want = Vec::new();
        for (s, e) in segments(lo, hi) {
            for &(reg, row) in &regs {
                for a in 0..arrays {
                    let off = reg + (a * max_ctx + base + s) * row;
                    want.extend_from_slice(&src[off..off + (e - s) * row]);
                }
            }
        }
        assert!(img == want, "image layout");
        let dev2 = g.alloc(total).unwrap();
        dev2.zero().unwrap();
        rows(&dev2).load(&g, lo, hi, &mut &img[..]).unwrap();
        let back: Vec<u8> = dev2.read().unwrap();
        let mut expect = vec![0u8; total];
        for &(reg, row) in &regs {
            for a in 0..arrays {
                let off = reg + (a * max_ctx + base + lo) * row;
                let n = (hi - lo) * row;
                expect[off..off + n].copy_from_slice(&src[off..off + n]);
            }
        }
        assert!(back == expect, "rows loaded back");
        // Nothing to copy: no staging at all.
        r.save(&g, 5, 5, &mut Vec::new()).unwrap();
    }

    /// Page boxes read one after another (as `tier::Pages`).
    struct PagesRead<'b> {
        pages: std::slice::Iter<'b, Box<[u8]>>,
        cur: &'b [u8],
    }

    impl Read for PagesRead<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            while self.cur.is_empty() {
                match self.pages.next() {
                    Some(p) => self.cur = &p[..],
                    None => return Ok(0),
                }
            }
            let n = buf.len().min(self.cur.len());
            buf[..n].copy_from_slice(&self.cur[..n]);
            self.cur = &self.cur[n..];
            Ok(n)
        }
    }

    /// The GPU's staging kept across calls: saves and loads of one, then
    /// another row size (a page over a half: the halves grow), then the
    /// first again, each image equal to the one through a staging
    /// allocated afresh, and each load putting back exactly its rows; an
    /// odd and an even number of rounds (either half last); and an error
    /// halfway through a load (a source that ends early) leaves nothing in
    /// flight and the staging whole.
    #[test]
    fn staging_kept_across_calls() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        // (arrays, row bytes, positions): gpt-oss's 48 KiB a position (3
        // MiB pages, 5 a round: 7 rounds, then 8), and 8 KiB rows (24 MiB
        // pages, over a half).
        let shapes = [
            (48usize, 1024usize, 64 * 5 * 7 - 9),
            (48, 8192, 200),
            (48, 1024, 64 * 5 * 8),
        ];
        for (pass, &(arrays, row, n)) in shapes.iter().chain(&shapes[..1]).enumerate() {
            let max_ctx = n + 70;
            let total = arrays * max_ctx * row;
            let src: Vec<u8> = (0..total).map(|i| (i * 7 + i / 251 + pass) as u8).collect();
            let dev = g.alloc(total).unwrap();
            dev.write(&src).unwrap();
            let rows = |kv| Rows {
                tab: None,
                kv,
                max_ctx,
                base: 33,
                len: max_ctx - 33,
                regions: vec![row],
                arrays,
            };
            let (lo, hi) = (5, n);
            let mut img = Vec::new();
            rows(&dev).save(&g, lo, hi, &mut img).unwrap();
            assert!(
                g.stage_held() >= 2 * PAGE * row * arrays,
                "pass {pass}: both halves, a page each at least"
            );
            g.stage_release();
            let mut want = Vec::new();
            rows(&dev).save(&g, lo, hi, &mut want).unwrap();
            assert!(img == want, "pass {pass}: the image as a fresh staging's");
            let dev2 = g.alloc(total).unwrap();
            dev2.zero().unwrap();
            rows(&dev2).load(&g, lo, hi, &mut &img[..]).unwrap();
            let back: Vec<u8> = dev2.read().unwrap();
            let mut expect = vec![0u8; total];
            for a in 0..arrays {
                let off = (a * max_ctx + 33 + lo) * row;
                let m = (hi - lo) * row;
                expect[off..off + m].copy_from_slice(&src[off..off + m]);
            }
            assert!(back == expect, "pass {pass}: rows loaded back");
            // A source that ends early: an error, nothing left in flight,
            // and the next load through the same staging is whole.
            let short = &img[..img.len() - 1];
            assert!(rows(&dev2).load(&g, lo, hi, &mut &short[..]).is_err());
            dev2.zero().unwrap();
            rows(&dev2).load(&g, lo, hi, &mut &img[..]).unwrap();
            let back: Vec<u8> = dev2.read().unwrap();
            assert!(back == expect, "pass {pass}: after an error");
        }
        // A half is lent once at a time.
        let h = g.stage_half(0, 1).unwrap();
        assert!(g.stage_half(0, 1).is_err());
        drop(h);
        drop(g.stage_half(0, 1).unwrap());
    }

    /// `SPIN` on the main stream for `ms` (its stop flag never set): the
    /// copies enqueued after it wait that long. The module and flag live
    /// as long as the `Hold`; drop it only after a wait for the stream.
    struct Hold<'g> {
        m: crate::cuda::Module<'g>,
        flag: DevBuf<'g>,
    }

    impl<'g> Hold<'g> {
        fn new(gpu: &'g Gpu) -> Hold<'g> {
            let m = crate::cuda::Module::load(gpu, SPIN, &crate::cuda::KERNEL_OPTS)
                .unwrap()
                .0;
            let flag = gpu.alloc(4).unwrap();
            flag.write(&[0u32]).unwrap();
            Hold { m, flag }
        }

        fn run(&self, gpu: &Gpu, ms: u64) {
            let k = self.m.function("bw_spin").unwrap();
            let args = [self.flag.arg(), crate::cuda::Arg::U64(ms * 1_000_000)];
            // SAFETY: bw_spin's two parameters; it reads flag's 4 bytes,
            // which live as long as we do (the caller waits for the stream
            // before dropping us).
            unsafe { gpu.launch(&k, (1, 1, 1), (32, 1, 1), 0, &args) }.unwrap();
        }
    }

    /// The kept staging's fence (`Gpu::settle_mem`'s event wait) is what
    /// keeps the host off a half whose copies haven't run. With the main
    /// stream held ~50 ms (`Hold`) before a save and a load, every copy
    /// waits behind it while the host goes on: without that wait a save
    /// writes out the halves' stale bytes (another cache's, saved just
    /// before), and a load refills half 0 with round 2 before round 0's
    /// copies read it. Mutation-checked: with the `cuEventSynchronize` in
    /// `settle_mem` commented out, this test fails (docs/log).
    #[test]
    fn staging_fenced_behind_a_held_stream() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        // gpt-oss's 48 KiB a position: 3 MiB pages, 5 a round, 8 rounds.
        let (arrays, row, n) = (48usize, 1024usize, 64 * 5 * 8);
        let total = arrays * n * row;
        let rows = |kv| Rows {
            tab: None,
            kv,
            max_ctx: n,
            base: 0,
            len: n,
            regions: vec![row],
            arrays,
        };
        let a: Vec<u8> = (0..total).map(|i| (i * 7 + i / 251) as u8).collect();
        let b: Vec<u8> = (0..total).map(|i| (i * 13 + i / 509 + 1) as u8).collect();
        let (da, db) = (g.alloc(total).unwrap(), g.alloc(total).unwrap());
        da.write(&a).unwrap();
        db.write(&b).unwrap();
        // b's image, from kvsave's layout (not through the staging).
        let mut want = Vec::new();
        for (s, e) in segments(0, n) {
            for k in 0..arrays {
                let off = (k * n + s) * row;
                want.extend_from_slice(&b[off..off + (e - s) * row]);
            }
        }
        let hold = Hold::new(&g);
        // The halves hold a's last two rounds; then b's save, held.
        rows(&da).save(&g, 0, n, &mut Vec::new()).unwrap();
        let t0 = Instant::now();
        hold.run(&g, 50);
        let mut img = Vec::new();
        rows(&db).save(&g, 0, n, &mut img).unwrap();
        let held = t0.elapsed();
        assert!(
            held.as_millis() >= 40,
            "the save waited for the hold ({held:?})"
        );
        assert!(img == want, "save behind a held stream: the copies' bytes");
        // b's image loaded into a zeroed cache, held.
        let dev = g.alloc(total).unwrap();
        dev.zero().unwrap();
        g.sync().unwrap();
        let t0 = Instant::now();
        hold.run(&g, 50);
        rows(&dev).load(&g, 0, n, &mut &want[..]).unwrap();
        let held = t0.elapsed();
        assert!(
            held.as_millis() >= 40,
            "the load waited for the hold ({held:?})"
        );
        assert!(dev.read::<u8>().unwrap() == b, "load behind a held stream");
        g.sync().unwrap();
    }

    /// #287 review (gpt-5.6-sol, SHOULD 1): a staging half is freed only
    /// after a fence that succeeded. The `Gpu`'s driver table is the real one
    /// with `cuEventRecord` and `cuStreamSynchronize` failing on demand
    /// (`FAIL`) and `cuMemFreeHost` logging what it frees. A half dropped
    /// with a copy enqueued while both fail is retired (lent); then
    /// `Gpu::drop`: with the stream wait still failing, the half is leaked,
    /// not freed; with it back, the same sequence frees it.
    #[test]
    fn staging_freed_only_after_a_fence() {
        use crate::cuda::ffi::{CUevent, CUresult, CUstream, Driver};
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use std::sync::{Mutex, OnceLock};
        static REAL: OnceLock<&'static Driver> = OnceLock::new();
        static FAIL: AtomicBool = AtomicBool::new(false);
        static FREED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        /// CUDA_ERROR_UNKNOWN.
        const UNKNOWN: CUresult = 999;
        unsafe extern "C" fn record(e: CUevent, s: CUstream) -> CUresult {
            if FAIL.load(SeqCst) {
                return UNKNOWN;
            }
            // SAFETY: the caller's arguments, to the real entry point.
            unsafe { (REAL.get().unwrap().cuEventRecord)(e, s) }
        }
        unsafe extern "C" fn stream_sync(s: CUstream) -> CUresult {
            if FAIL.load(SeqCst) {
                return UNKNOWN;
            }
            // SAFETY: as `record`.
            unsafe { (REAL.get().unwrap().cuStreamSynchronize)(s) }
        }
        unsafe extern "C" fn free_host(p: *mut c_void) -> CUresult {
            FREED.lock().unwrap().push(p as usize);
            // SAFETY: as `record`.
            unsafe { (REAL.get().unwrap().cuMemFreeHost)(p) }
        }
        for leak in [true, false] {
            let Some(mut g) = crate::testutil::gpu() else {
                return;
            };
            // Holds the primary context past `g`'s drop: the leaked half is
            // freed through it at the end.
            let keep = Gpu::open().unwrap();
            let real: &'static Driver = REAL.get_or_init(|| g.d);
            // SAFETY: a table of fn pointers: plain bits, no drop.
            let mut fake: Driver = unsafe { std::ptr::read(real) };
            fake.cuEventRecord = record;
            fake.cuStreamSynchronize = stream_sync;
            fake.cuMemFreeHost = free_host;
            g.d = Box::leak(Box::new(fake));
            let dev = g.alloc(4096).unwrap();
            let half = g.stage_half(0, 4096).unwrap();
            half.copy_to(&dev, 0, 4096).unwrap();
            // The copy ran; the fences below decide alone.
            g.sync().unwrap();
            drop(dev);
            let (p, e) = {
                let st = g.stage.borrow();
                let m = st[0].as_ref().unwrap();
                (m.p as usize, m.done)
            };
            FREED.lock().unwrap().clear();
            FAIL.store(true, SeqCst);
            drop(half);
            assert!(
                g.stage.borrow()[0].as_ref().unwrap().lent,
                "leak {leak}: both fences failed: the half is retired"
            );
            FAIL.store(leak, SeqCst);
            drop(g);
            FAIL.store(false, SeqCst);
            let freed = FREED.lock().unwrap().contains(&p);
            if leak {
                assert!(!freed, "no fence succeeded: the half is leaked, not freed");
                keep.bind().unwrap();
                // SAFETY: the leaked half's event and allocation, in `keep`'s
                // (the primary) context, no copy in flight (the sync above).
                unsafe {
                    (real.cuEventDestroy_v2)(e);
                    (real.cuMemFreeHost)(p as *mut c_void);
                }
            } else {
                assert!(freed, "the stream wait succeeded: the half is freed");
            }
        }
    }

    /// #285's `save` / `load` loop through `host`, kept across calls (the
    /// bench's "kept, serial"): rounds of up to 64 MiB, each its host copy
    /// and its DMA one after the other (`bytes_mut` waits for the stream).
    fn serial(rows: &Rows, host: &mut HostBuf, img: &mut [u8], to_dev: bool) {
        let segs = segments(0, rows.len);
        let rb = rows.row_bytes();
        let per = ((64 << 20) / (PAGE * rb)).max(1);
        let mut pos = 0;
        for ch in segs.chunks(per) {
            let n: usize = ch.iter().map(|s| (s.1 - s.0) * rb).sum();
            if to_dev {
                host.bytes_mut().unwrap()[..n].copy_from_slice(&img[pos..pos + n]);
            }
            let mut at = 0;
            for &(s, e) in ch {
                rows.page(host, at, s, e, to_dev).unwrap();
                at += (e - s) * rb;
            }
            if !to_dev {
                img[pos..pos + n].copy_from_slice(&host.bytes_mut().unwrap()[..n]);
            }
            pos += n;
        }
    }

    /// D2H and H2D bandwidth for a 7B-shaped slot (28 layers, kv_dim 512,
    /// f16: 1 KiB rows, 56 arrays) of `AXON_BW_CTX` (default 32768)
    /// positions: contiguous, one 2D copy for the slot, one per 64-position
    /// page, and the other page copy shapes of `copy_paths`.
    /// `cargo test kvio::tests::bandwidth -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bandwidth() {
        let Some(g) = crate::testutil::gpu() else {
            return;
        };
        let ctx: usize = std::env::var("AXON_BW_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32768);
        let (arrays, row) = (56, 1024);
        let bytes = arrays * ctx * row;
        let info = g.info().unwrap();
        eprintln!(
            "device {} ({}), slot {ctx} positions = {:.3} GiB",
            info.name,
            info.arch(),
            bytes as f64 / (1u64 << 30) as f64
        );
        gpu_state("start");
        let dev = g.alloc(bytes).unwrap();
        let host = g.host_alloc(bytes).unwrap();
        let gbs = |s: f64| bytes as f64 / s / 1e9;
        let n = 7;
        let report =
            |what: &str, s: f64| eprintln!("BW {what:<34} {:8.2} ms {:7.2} GB/s", s * 1e3, gbs(s));
        let s = time(&g, n, || host.copy_from(&dev, 0, bytes).unwrap());
        report("D2H contiguous", s);
        let s = time(&g, n, || host.copy_to(&dev, 0, bytes).unwrap());
        report("H2D contiguous", s);
        let rows = Rows {
            tab: None,
            kv: &dev,
            max_ctx: ctx,
            base: 0,
            len: ctx,
            regions: vec![row],
            arrays,
        };
        let s = time(&g, n, || {
            host.copy_2d_from(0, ctx * row, &dev, 0, ctx * row, (ctx * row, arrays))
                .unwrap()
        });
        report("D2H one 2D copy", s);
        let s = time(&g, n, || {
            host.copy_2d_to(0, ctx * row, &dev, 0, ctx * row, (ctx * row, arrays))
                .unwrap()
        });
        report("H2D one 2D copy", s);
        for page in [16, 64, 256] {
            let s = time(&g, n, || {
                for p in 0..ctx / page {
                    let at = p * page * row * arrays;
                    host.copy_2d_from(
                        at,
                        page * row,
                        &dev,
                        p * page * row,
                        ctx * row,
                        (page * row, arrays),
                    )
                    .unwrap();
                }
            });
            report(&format!("D2H 2D per {page}-pos page"), s);
            let s = time(&g, n, || {
                for p in 0..ctx / page {
                    let at = p * page * row * arrays;
                    host.copy_2d_to(
                        at,
                        page * row,
                        &dev,
                        p * page * row,
                        ctx * row,
                        (page * row, arrays),
                    )
                    .unwrap();
                }
            });
            report(&format!("H2D 2D per {page}-pos page"), s);
        }
        copy_paths(&g, &dev, &host, (ctx, arrays, row), "");
        gpu_state("after the copies, idle");
        // Again with the GPU busy (`Spin`): today's 2D page copy and the
        // other shapes.
        let spin = Spin::start(&g);
        gpu_state("busy");
        for to_dev in [false, true] {
            let s = time(&g, n, || {
                for p in 0..ctx / 64 {
                    let (at, off, w) = (p * 64 * row * arrays, p * 64 * row, 64 * row);
                    if to_dev {
                        host.copy_2d_to(at, w, &dev, off, ctx * row, (w, arrays))
                    } else {
                        host.copy_2d_from(at, w, &dev, off, ctx * row, (w, arrays))
                    }
                    .unwrap();
                }
            });
            let d = if to_dev { "H2D" } else { "D2H" };
            report(&format!("{d} 2D per 64-pos page (busy)"), s);
        }
        copy_paths(&g, &dev, &host, (ctx, arrays, row), " (busy)");
        gpu_state("busy, at the end");
        spin.stop();
        // The RAM tier's costs (serve --cache-ram): a pinned slab's
        // allocation (cuMemHostAlloc + zeroing), and one page's D2H / H2D
        // alone (the write-behind's unit), each a median of n.
        for mib in [64usize, 256] {
            let t = time(&g, n, || drop(g.host_alloc(mib << 20).unwrap()));
            eprintln!(
                "BW host_alloc {mib:>4} MiB (+ free)          {:8.2} ms",
                t * 1e3
            );
            // SAFETY: never read: allocated and freed.
            let t = time(&g, n, || {
                drop(unsafe { g.host_alloc_uninit(mib << 20) }.unwrap())
            });
            eprintln!(
                "BW host_alloc_uninit {mib:>4} MiB (+ free)   {:8.2} ms",
                t * 1e3
            );
            let al = g.host_allocator();
            let t = time(&g, n, || {
                let a = al.alloc(mib << 20).unwrap();
                // SAFETY: ours, never adopted, no copy.
                unsafe { al.free(a) };
            });
            eprintln!(
                "BW HostAllocator {mib:>4} MiB (+ free)      {:8.2} ms",
                t * 1e3
            );
        }
        let page = 64 * row * arrays;
        let s = time(&g, 31, || {
            host.copy_2d_from(0, 64 * row, &dev, 0, ctx * row, (64 * row, arrays))
                .unwrap()
        });
        eprintln!(
            "BW D2H one 64-pos page ({:.2} MiB)       {:8.3} ms {:7.2} GB/s",
            page as f64 / (1u64 << 20) as f64,
            s * 1e3,
            page as f64 / s / 1e9
        );
        let s = time(&g, 31, || {
            host.copy_2d_to(0, 64 * row, &dev, 0, ctx * row, (64 * row, arrays))
                .unwrap()
        });
        eprintln!(
            "BW H2D one 64-pos page                  {:8.3} ms {:7.2} GB/s",
            s * 1e3,
            page as f64 / s / 1e9
        );
        // The file path's staging, to and from RAM (pre-touched: no page
        // faults) and, with AXON_BW_FILE, a file.
        // "(staged)": the product's path (`save_kv` / `load_kv`: the GPU's
        // kept staging, double-buffered; time() warms it up); "(fresh
        // staging)": its halves allocated per call, as the staging was up
        // to #285 (which also ran each round's copy and DMA one after the
        // other).
        let mut img = vec![1u8; bytes];
        let s = time(&g, 3, || rows.save(&g, 0, ctx, &mut &mut img[..]).unwrap());
        report("save() to RAM (staged)", s);
        let s = time(&g, 3, || rows.load(&g, 0, ctx, &mut &img[..]).unwrap());
        report("load() from RAM (staged)", s);
        let s = time(&g, 3, || {
            g.stage_release();
            rows.save(&g, 0, ctx, &mut &mut img[..]).unwrap()
        });
        report("save() to RAM (fresh staging)", s);
        let s = time(&g, 3, || {
            g.stage_release();
            rows.load(&g, 0, ctx, &mut &img[..]).unwrap()
        });
        report("load() from RAM (fresh staging)", s);
        // The split of the gain: #285's serial loop with its 64 MiB buffer
        // kept (no allocation per call, no overlap), and the bare host
        // copy, RAM to and from a pinned half in 16 MiB rounds (no DMA).
        let mut one = g.host_alloc(64 << 20).unwrap();
        let s = time(&g, 3, || serial(&rows, &mut one, &mut img, false));
        report("save() to RAM (kept, serial)", s);
        let s = time(&g, 3, || serial(&rows, &mut one, &mut img, true));
        report("load() from RAM (kept, serial)", s);
        drop(one);
        {
            let mut h = g.stage_half(0, STAGE).unwrap();
            let half = h.bytes_mut().unwrap();
            let s = time(&g, 3, || {
                for c in img.chunks(STAGE) {
                    half[..c.len()].copy_from_slice(c);
                }
            });
            report("memcpy RAM -> pinned half", s);
            let s = time(&g, 3, || {
                for c in img.chunks_mut(STAGE) {
                    let n = c.len();
                    c.copy_from_slice(&half[..n]);
                }
            });
            report("memcpy pinned half -> RAM", s);
        }
        // The one cache's tier reads its pages one after another
        // (`tier::Pages`): the same bytes from page-sized boxes.
        let pages: Vec<Box<[u8]>> = img
            .chunks(64 * row * arrays)
            .map(|c| c.to_vec().into_boxed_slice())
            .collect();
        drop(img);
        let s = time(&g, 3, || {
            let mut r = PagesRead {
                pages: pages.iter(),
                cur: &[],
            };
            rows.load(&g, 0, ctx, &mut r).unwrap()
        });
        report("load() from 64-pos pages (staged)", s);
        drop(pages);
        if let Ok(f) = std::env::var("AXON_BW_FILE") {
            let t0 = Instant::now();
            let mut w = std::io::BufWriter::new(std::fs::File::create(&f).unwrap());
            rows.save(&g, 0, ctx, &mut w).unwrap();
            w.into_inner().unwrap().sync_all().unwrap();
            report("save() to file + fsync", t0.elapsed().as_secs_f64());
            let s = time(&g, 3, || {
                let mut r = std::io::BufReader::new(std::fs::File::open(&f).unwrap());
                rows.load(&g, 0, ctx, &mut r).unwrap()
            });
            report("load() from file (page cache)", s);
            let _ = std::fs::remove_file(&f);
        }
    }
}
