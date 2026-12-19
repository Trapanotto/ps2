//! Triangle rasterisation row by row in stages, for every drawing feature.
//!
//! The reference is the per-pixel loop of `Gs::draw_triangle` (`shade` + `plot`, also used with
//! `Gs::generic_only` / `Gs::tri_reference`). This module produces bit-identical results:
//!
//! - Coverage: the row bounds of every edge are `floor(cc / (16 |dy|))` with `cc` growing by
//!   `16 dx` per row; they are stepped as quotient + remainder (exact integer arithmetic), which
//!   equals the per-row division of the reference.
//! - Attributes: the start values of each row are evaluated with the reference's expression and
//!   then stepped per pixel with the same f64 additions (each attribute is stepped independently,
//!   so attributes a draw does not use can be skipped).
//! - Order of memory accesses: within a row all reads of a stage (depth, destination alpha,
//!   texels) happen before the writes of later stages. This cannot be observed because the frame
//!   and Z areas the rows touch are disjoint, the texture lies outside the written areas (or is a
//!   decoded copy, `TexKind::Lin`) and within one row every pixel has its own frame and Z address
//!   (the swizzles are bijective over the 2048 pixel wide address space). When the areas are not
//!   provably disjoint, `tri_rows` declines and the reference loop draws the triangle.

use super::draw::{cl8, ffloor, floor_div, texture_disjoint_rect, TriSetup};
use super::pixel::*;
use super::span::{combine_const, combine_var, fb_z_disjoint, write_row};
use super::vram::*;

/// Pixel flags of a row: passes the destination alpha and depth tests; Z write / frame write
/// disabled by the alpha test; alpha channel masked by the alpha test (AFAIL = RGB_ONLY).
const OK: u8 = 1;
const NOZ: u8 = 2;
const NOFB: u8 = 4;
const AMASK: u8 = 8;

/// One edge's row bound, stepped exactly: `q = floor(cc / d)`, `r = cc - q * d` (0 <= r < d),
/// for `d = 16 |dy|`; horizontal edges (`dy == 0`) keep `cc` in `q`.
#[derive(Clone, Copy)]
struct Edge {
    dy: i64,
    q: i64,
    r: i64,
    d: i64,
    sq: i64,
    sr: i64,
}

impl Edge {
    #[inline(always)]
    fn new((xa, ya, dx, dy, bias): (i64, i64, i64, i64, i64), py: i64) -> Edge {
        let cc = dx * (py * 16 - ya) + dy * xa - bias;
        let step = 16 * dx;
        if dy == 0 {
            return Edge { dy, q: cc, r: 0, d: 1, sq: step, sr: 0 };
        }
        let d = 16 * dy.abs();
        let q = floor_div(cc, d);
        let sq = floor_div(step, d);
        Edge { dy, q, r: cc - q * d, d, sq, sr: step - sq * d }
    }

    #[inline(always)]
    fn step(&mut self) {
        self.q += self.sq;
        self.r += self.sr;
        if self.r >= self.d {
            self.r -= self.d;
            self.q += 1;
        }
    }
}

/// Covered pixel range [lo, hi] of the current row (same values as `tri_row_bounds`).
#[inline(always)]
fn bounds(c: &DrawCtx, e: &[Edge; 3]) -> (i64, i64) {
    let mut lo = c.sc[0] as i64;
    let mut hi = c.sc[2] as i64;
    for e in e {
        if e.dy == 0 {
            if e.q < 0 {
                return (lo, lo - 1);
            }
        } else if e.dy > 0 {
            hi = hi.min(e.q);
        } else {
            lo = lo.max(-e.q);
        }
    }
    (lo, hi)
}

/// `cl8` without the saturating conversion: clamping in f64 first gives the same value for
/// every input (NaN included: both give 0).
#[inline(always)]
fn cl8f(v: f64) -> u32 {
    let v = if v > 0.0 { v } else { 0.0 };
    let v = if v < 255.0 { v } else { 255.0 };
    v as u32
}

/// `(z as u32).min(zmax)` (same reasoning as `cl8f`).
#[inline(always)]
fn clz(z: f64, zmax: f64) -> u32 {
    let z = if z > 0.0 { z } else { 0.0 };
    let z = if z < zmax { z } else { zmax };
    z as u32
}

/// Row buffers.
#[derive(Default)]
struct Bufs {
    fl: Vec<u8>,
    fa: Vec<u32>,
    za: Vec<u32>,
    zv: Vec<u32>,
    cols: Vec<u32>,
    fog: Vec<u32>,
    uu: Vec<i32>,
    vv: Vec<i32>,
    tb: Vec<u32>,
    wf: Vec<bool>,
}

impl Bufs {
    fn reserve(&mut self, n: usize) {
        if self.fl.len() >= n {
            return;
        }
        self.fl.resize(n, 0);
        for v in [&mut self.fa, &mut self.za, &mut self.zv, &mut self.cols, &mut self.fog, &mut self.tb] {
            v.resize(n, 0);
        }
        self.uu.resize(n, 0);
        self.vv.resize(n, 0);
        self.wf.resize(n, false);
    }
}

thread_local! {
    static BUFS: std::cell::RefCell<Bufs> = std::cell::RefCell::new(Bufs::default());
}

/// Packed colour of 4 channel values.
#[inline(always)]
fn pack(v: &[f64]) -> u32 {
    cl8f(v[0]) | cl8f(v[1]) << 8 | cl8f(v[2]) << 16 | cl8f(v[3]) << 24
}

/// Gouraud colours of a row (packed), stepped like the reference.
#[inline(never)]
fn colors_row(mut v: [f64; 4], sx: [f64; 4], cols: &mut [u32]) {
    for p in cols.iter_mut() {
        *p = pack(&v);
        for k in 0..4 {
            v[k] += sx[k];
        }
    }
}

/// Integer texture coordinates (1/16 texel) of a row, stepped like the reference.
#[inline(never)]
fn coords_row(c: &DrawCtx, vals: &[f64; 8], sx: &[f64; 8], uu: &mut [i32], vv: &mut [i32]) {
    let (mut ss, mut tt, mut q) = (vals[5], vals[6], vals[7]);
    let n = uu.len();
    let vv = &mut vv[..n];
    if c.fst {
        for i in 0..n {
            uu[i] = ffloor(ss);
            vv[i] = ffloor(tt);
            ss += sx[5];
            tt += sx[6];
        }
    } else if sx[7] == 0.0 && q != 0.0 {
        // q + 0.0 == q (q is not -0.0): the same reciprocal for the whole row.
        let iq = 1.0 / q;
        for i in 0..n {
            uu[i] = ffloor(ss * iq * c.tw16);
            vv[i] = ffloor(tt * iq * c.th16);
            ss += sx[5];
            tt += sx[6];
        }
    } else {
        for i in 0..n {
            let iq = 1.0 / q;
            uu[i] = ffloor(ss * iq * c.tw16);
            vv[i] = ffloor(tt * iq * c.th16);
            ss += sx[5];
            tt += sx[6];
            q += sx[7];
        }
    }
}

/// `wrap` with the mode fixed at compile time (`M` < 4) or read at run time (`M` == 4).
#[inline(always)]
fn wrap_m<const M: u32>(c: i32, mode: u32, size: i32, min: i32, max: i32) -> i32 {
    wrap(c, if M == 4 { mode } else { M }, size, min, max)
}

/// Texels of a row from a decoded texture (`TexKind::Lin`), as `sample`; pixels without `OK`
/// are skipped.
#[inline(never)]
fn lin_row<const LIN: bool, const WS: u32, const WT: u32>(t: &TexCtx, lin: &[u32], uu: &[i32], vv: &[i32], fl: &[u8], tb: &mut [u32]) {
    let n = tb.len();
    let (uu, vv, fl) = (&uu[..n], &vv[..n], &fl[..n]);
    let at = |x: i32, y: i32| lin[(((y as u32) << t.tws) | x as u32) as usize];
    let wx = |k: i32| wrap_m::<WS>(k, t.wms, t.w, t.minu, t.maxu);
    let wy = |k: i32| wrap_m::<WT>(k, t.wmt, t.h, t.minv, t.maxv);
    for i in 0..n {
        if fl[i] & OK == 0 {
            continue;
        }
        let (u, v) = (uu[i], vv[i]);
        tb[i] = if !LIN {
            at(wx(u >> 4), wy(v >> 4))
        } else {
            let (u, v) = (u - 8, v - 8);
            let (u0, v0) = (u >> 4, v >> 4);
            let (x0, x1, y0, y1) = (wx(u0), wx(u0 + 1), wy(v0), wy(v0 + 1));
            bilinear4((u & 15) as u32, (v & 15) as u32, at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1))
        };
    }
}

/// Texels of a row (pixels with `OK`).
#[allow(clippy::too_many_arguments)]
fn texels_row(c: &DrawCtx, pal: &[u32; 256], vram: &Vram, lin: &[u32], uu: &[i32], vv: &[i32], fl: &[u8], tb: &mut [u32]) {
    let t = &c.tex;
    let n = tb.len();
    if t.kind == TexKind::Lin {
        macro_rules! go {
            ($l:literal) => {
                match (t.wms, t.wmt) {
                    (0, 0) => lin_row::<$l, 0, 0>(t, lin, uu, vv, fl, tb),
                    (1, 1) => lin_row::<$l, 1, 1>(t, lin, uu, vv, fl, tb),
                    (0, 1) => lin_row::<$l, 0, 1>(t, lin, uu, vv, fl, tb),
                    (1, 0) => lin_row::<$l, 1, 0>(t, lin, uu, vv, fl, tb),
                    _ => lin_row::<$l, 4, 4>(t, lin, uu, vv, fl, tb),
                }
            };
        }
        if t.linear {
            go!(true)
        } else {
            go!(false)
        }
        return;
    }
    let (uu, vv, fl) = (&uu[..n], &vv[..n], &fl[..n]);
    for i in 0..n {
        if fl[i] & OK != 0 {
            tb[i] = sample(t, pal, vram, lin, uu[i], vv[i]);
        }
    }
}

/// Fog (`plot`'s formula) on packed colours.
#[inline(never)]
fn fog_row(c: &DrawCtx, fog: &[u32], tb: &mut [u32]) {
    let [fr, fg, fb] = c.fogcol;
    for (p, &f) in tb.iter_mut().zip(fog) {
        let f = f as i32;
        let v = *p;
        let ch = |k: u32, fc: i32| (((f * ((v >> k) & 0xFF) as i32 + (255 - f) * fc) >> 8) as u32) << k;
        *p = ch(0, fr) | ch(8, fg) | ch(16, fb) | (v & 0xFF00_0000);
    }
}

/// Alpha test: update the pixel flags as `plot` does with the test result.
#[inline(never)]
fn atest_row(c: &DrawCtx, src: &[u32], fl: &mut [u8]) {
    let fail = match c.afail {
        0 => OK,
        1 => NOZ,
        2 => NOFB,
        _ => NOZ | AMASK,
    };
    for (f, &s) in fl.iter_mut().zip(src) {
        if *f & OK != 0 && !atest(c.atst, (s >> 24) as i32, c.aref) {
            // AFAIL = KEEP: clear OK; otherwise set the disabling bits.
            *f = if fail == OK { 0 } else { *f | fail };
        }
    }
}

/// Depth values, depth test (into `OK`) of a row.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn depth_row<const ZF: u8>(vram: &Vram, za: &[u32], zv: &mut [u32], mut z: f64, zsx: f64, zmax: f64, ztst: u32, fl: &mut [u8]) {
    let n = zv.len();
    let (za, fl) = (&za[..n], &mut fl[..n]);
    for i in 0..n {
        let zi = clz(z, zmax);
        z += zsx;
        zv[i] = zi;
        if fl[i] & OK == 0 || ztst < 2 {
            continue;
        }
        let a = za[i];
        let zd = match ZF {
            FMT16 => (vram[(a >> 1) as usize & (VRAM_WORDS - 1)] >> ((a & 1) << 4)) & 0xFFFF,
            FMT24 => vram[a as usize & (VRAM_WORDS - 1)] & 0xFF_FFFF,
            _ => vram[a as usize & (VRAM_WORDS - 1)],
        };
        let pass = if ztst == 2 { zi >= zd } else { zi > zd };
        if !pass {
            fl[i] &= !OK;
        }
    }
}

/// Depth writes of a row (pixels with `OK` and without `NOZ`).
#[inline(never)]
fn zwrite_row<const ZF: u8>(vram: &mut Vram, za: &[u32], zv: &[u32], fl: &[u8]) {
    let n = zv.len();
    let (za, fl) = (&za[..n], &fl[..n]);
    for i in 0..n {
        if fl[i] & (OK | NOZ) != OK {
            continue;
        }
        let (a, z) = (za[i], zv[i]);
        match ZF {
            FMT16 => {
                let w = (a >> 1) as usize & (VRAM_WORDS - 1);
                let s = (a & 1) << 4;
                vram[w] = (vram[w] & !(0xFFFF << s)) | ((z & 0xFFFF) << s);
            }
            FMT24 => {
                let w = a as usize & (VRAM_WORDS - 1);
                vram[w] = (vram[w] & 0xFF00_0000) | (z & 0xFF_FFFF);
            }
            _ => vram[a as usize & (VRAM_WORDS - 1)] = z,
        }
    }
}

/// Destination alpha test of a row (into `OK`), as `plot` (not for 24-bit frames).
fn date_row<const F16: bool>(c: &DrawCtx, vram: &Vram, fa: &[u32], fl: &mut [u8]) {
    for (f, &a) in fl.iter_mut().zip(fa) {
        let bit = if F16 {
            (vram[(a >> 1) as usize & (VRAM_WORDS - 1)] >> ((a & 1) << 4)) & 0x8000 != 0
        } else {
            vram[a as usize & (VRAM_WORDS - 1)] >> 31 != 0
        };
        if bit != c.datm {
            *f &= !OK;
        }
    }
}

#[inline(always)]
fn blend1(c: &DrawCtx, cs: i32, cd: i32, cc: i32) -> i32 {
    let sel = |s: u32| match s {
        0 => cs,
        1 => cd,
        _ => 0,
    };
    (((sel(c.ba) - sel(c.bb)) * cc) >> 7) + sel(c.bd)
}

#[inline(always)]
fn mask16(m: u32) -> u32 {
    ((m >> 3) & 0x1F) | (((m >> 11) & 0x1F) << 5) | (((m >> 19) & 0x1F) << 10) | ((m >> 31) << 15)
}

/// Blend, dither, clamp and masked write of a row in any frame format: the tail of `plot`
/// (pixels with `OK` and without `NOFB`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn color_row<const FMT: u8>(c: &DrawCtx, vram: &mut Vram, py: i32, lo: i32, fa: &[u32], src: &[u32], fl: &[u8]) {
    let n = src.len();
    let (fa, fl) = (&fa[..n], &fl[..n]);
    let dim = &c.dimx[(py & 3) as usize];
    for i in 0..n {
        if fl[i] & (OK | NOFB) != OK {
            continue;
        }
        let s = src[i];
        let (mut r, mut g, mut b, a) = ((s & 0xFF) as i32, ((s >> 8) & 0xFF) as i32, ((s >> 16) & 0xFF) as i32, (s >> 24) as i32);
        let fbmsk = if fl[i] & AMASK != 0 { c.fbmsk | 0xFF00_0000 } else { c.fbmsk };
        let a_ = fa[i];
        let rd = |vram: &Vram| {
            if FMT == FMT16 {
                (vram[(a_ >> 1) as usize & (VRAM_WORDS - 1)] >> ((a_ & 1) << 4)) & 0xFFFF
            } else {
                vram[a_ as usize & (VRAM_WORDS - 1)]
            }
        };
        if c.abe && (!c.pabe || a >= 0x80) {
            let dst = rd(vram);
            let (dr, dg, db, da) = match FMT {
                FMT16 => (
                    ((dst & 0x1F) << 3) as i32,
                    (((dst >> 5) & 0x1F) << 3) as i32,
                    (((dst >> 10) & 0x1F) << 3) as i32,
                    if dst & 0x8000 != 0 { 0x80 } else { 0 },
                ),
                FMT24 => ((dst & 0xFF) as i32, ((dst >> 8) & 0xFF) as i32, ((dst >> 16) & 0xFF) as i32, 0x80),
                _ => ((dst & 0xFF) as i32, ((dst >> 8) & 0xFF) as i32, ((dst >> 16) & 0xFF) as i32, (dst >> 24) as i32),
            };
            let cc = match c.bc {
                0 => a,
                1 => da,
                _ => c.fix,
            };
            r = blend1(c, r, dr, cc);
            g = blend1(c, g, dg, cc);
            b = blend1(c, b, db, cc);
        }
        if c.dither {
            let d = dim[((lo + i as i32) & 3) as usize];
            r += d;
            g += d;
            b += d;
        }
        if c.colclamp {
            r = r.clamp(0, 255);
            g = g.clamp(0, 255);
            b = b.clamp(0, 255);
        } else {
            r &= 0xFF;
            g &= 0xFF;
            b &= 0xFF;
        }
        let ao = ((a as u32) & 0xFF) | c.fba;
        if FMT == FMT16 {
            let c16 = ((r as u32) >> 3) | (((g as u32) >> 3) << 5) | (((b as u32) >> 3) << 10) | ((ao >> 7) << 15);
            let m = mask16(fbmsk);
            let out = if m == 0 { c16 } else { (c16 & !m) | (rd(vram) & m) };
            let w = (a_ >> 1) as usize & (VRAM_WORDS - 1);
            let sh = (a_ & 1) << 4;
            vram[w] = (vram[w] & !(0xFFFF << sh)) | ((out & 0xFFFF) << sh);
        } else {
            let c32 = (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (ao << 24);
            let m = if FMT == FMT24 { fbmsk | 0xFF00_0000 } else { fbmsk };
            let w = a_ as usize & (VRAM_WORDS - 1);
            vram[w] = if m == 0 { c32 } else { (c32 & !m) | (vram[w] & m) };
        }
    }
}

/// Unit addresses of pixels `lo..lo + n` of row `py` of a buffer.
#[inline(always)]
fn row_addrs(swz: &Swizzle, bp: u32, bw: u32, py: u32, lo: u32, out: &mut [u32]) {
    let r = swz.row(bp, bw, py);
    if swz.is32() {
        for (i, a) in out.iter_mut().enumerate() {
            *a = r.at32(lo + i as u32);
        }
    } else {
        for (i, a) in out.iter_mut().enumerate() {
            *a = r.at(lo + i as u32);
        }
    }
}

/// Draw a triangle row by row (see the module documentation). Returns the number of covered
/// pixels, or `None` (nothing drawn) if the staged order could be observable.
pub(super) fn tri_rows(c: &DrawCtx, pal: &[u32; 256], lin: &[u32], vram: &mut Vram, s: &TriSetup) -> Option<u64> {
    let ztest = c.zte && c.ztst >= 2;
    let zw = c.zwrite;
    let zuse = ztest || zw;
    let never = c.zte && c.ztst == 0;
    let tme = c.tme;
    let (x1, y0, y1) = (c.sc[2].max(0) as u32, s.ys.max(0) as u32, s.ye.max(0) as u32);
    if !never {
        if zuse && !fb_z_disjoint(c, x1, y0, y1) {
            return None;
        }
        if tme && c.tex.kind != TexKind::Lin && !texture_disjoint_rect(c, x1, y0, y1, zw) {
            return None;
        }
    }
    let date = c.date && c.fmt != FMT24;
    let atst = c.ate && c.atst != 1;
    // The 32-bit frame write of the sprite pipeline (`write_row`) covers this state.
    let simple_write = c.fmt == FMT32 && c.fbmsk == 0 && !c.dither && !(atst && c.afail == 3);
    let const_col = s.sx[..4].iter().all(|&g| g == 0.0);
    let zmax = c.zmax as f64;
    let mut edges = [Edge::new(s.edges[0], s.ys), Edge::new(s.edges[1], s.ys), Edge::new(s.edges[2], s.ys)];
    let mut total = 0u64;
    BUFS.with(|b| {
        let b = &mut *b.borrow_mut();
        for py in s.ys..=s.ye {
            let (lo, hi) = bounds(c, &edges);
            for e in &mut edges {
                e.step();
            }
            if !c.row_ok(py as i32) || lo > hi {
                continue;
            }
            let n = (hi - lo + 1) as usize;
            total += n as u64;
            if never {
                continue;
            }
            b.reserve(n);
            let fx = (lo * 16) as f64 - s.x0;
            let fy = (py * 16) as f64 - s.y0;
            let val = |k: usize| s.at0[k] + s.gx[k] * fx + s.gy[k] * fy;
            let (pyu, lou) = (py as u32, lo as u32);
            let fl = &mut b.fl[..n];
            fl.fill(OK);
            let fa = &mut b.fa[..n];
            row_addrs(c.fb_swz, c.fbp, c.fbw, pyu, lou, fa);
            if date {
                if c.fmt == FMT16 {
                    date_row::<true>(c, vram, fa, fl);
                } else {
                    date_row::<false>(c, vram, fa, fl);
                }
            }
            if zuse {
                let za = &mut b.za[..n];
                row_addrs(c.z_swz, c.zbp, c.fbw, pyu, lou, za);
                let z = s.z0 + s.zgx * fx + s.zgy * fy;
                let ztst = if ztest { c.ztst } else { 0 };
                match c.zfmt {
                    FMT16 => depth_row::<FMT16>(vram, za, &mut b.zv[..n], z, s.zsx, zmax, ztst, fl),
                    FMT24 => depth_row::<FMT24>(vram, za, &mut b.zv[..n], z, s.zsx, zmax, ztst, fl),
                    _ => depth_row::<FMT32>(vram, za, &mut b.zv[..n], z, s.zsx, zmax, ztst, fl),
                }
            }
            // Colours.
            let row_col = [val(0), val(1), val(2), val(3)];
            let varying = c.iip && !const_col;
            let tb = &mut b.tb[..n];
            if tme {
                let mut vals = [0f64; 8];
                vals[5] = val(5);
                vals[6] = val(6);
                if !c.fst {
                    vals[7] = val(7);
                }
                coords_row(c, &vals, &s.sx, &mut b.uu[..n], &mut b.vv[..n]);
                texels_row(c, pal, vram, lin, &b.uu[..n], &b.vv[..n], fl, tb);
                if varying {
                    colors_row(row_col, [s.sx[0], s.sx[1], s.sx[2], s.sx[3]], &mut b.cols[..n]);
                    combine_var(c, &b.cols[..n], tb);
                } else {
                    let cv = pack(&row_col);
                    combine_const(c, [0, 8, 16, 24].map(|k| ((cv >> k) & 0xFF) as i32), tb);
                }
            } else if varying {
                colors_row(row_col, [s.sx[0], s.sx[1], s.sx[2], s.sx[3]], tb);
            } else {
                tb.fill(pack(&row_col));
            }
            if c.fge {
                let mut f = val(4);
                for p in &mut b.fog[..n] {
                    *p = cl8(f) as u32;
                    f += s.sx[4];
                }
                fog_row(c, &b.fog[..n], tb);
            }
            if atst {
                atest_row(c, tb, fl);
            }
            if zw {
                let (za, zv) = (&b.za[..n], &b.zv[..n]);
                match c.zfmt {
                    FMT16 => zwrite_row::<FMT16>(vram, za, zv, fl),
                    FMT24 => zwrite_row::<FMT24>(vram, za, zv, fl),
                    _ => zwrite_row::<FMT32>(vram, za, zv, fl),
                }
            }
            if simple_write {
                let wf = &mut b.wf[..n];
                for (w, &f) in wf.iter_mut().zip(fl.iter()) {
                    *w = f & (OK | NOFB) == OK;
                }
                write_row::<true>(c, vram, c.abe, 0, fa, tb, wf);
            } else {
                match c.fmt {
                    FMT16 => color_row::<FMT16>(c, vram, py as i32, lo as i32, fa, tb, fl),
                    FMT24 => color_row::<FMT24>(c, vram, py as i32, lo as i32, fa, tb, fl),
                    _ => color_row::<FMT32>(c, vram, py as i32, lo as i32, fa, tb, fl),
                }
            }
        }
    });
    Some(total)
}
