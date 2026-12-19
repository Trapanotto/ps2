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
//!
//! Addresses: a pixel's unit address is `(base + xs[i]) & mask` with a per-row `base` and a
//! per-pixel `xs`. Separable layouts (32-bit) take `xs` from a table built once per triangle
//! (`SepAddr::x_part` over the triangle's x range); the others compute absolute addresses per row
//! (base 0).

use super::draw::{cl8, ffloor, floor_div, texture_disjoint_rect, TriSetup};
use super::pixel::*;
use super::span::{combine_const, combine_var, fb_z_disjoint, write_row};
use super::vram::*;

/// Pixel flags of a row. Before the alpha test a pixel has either both write bits (it passes
/// the destination alpha and depth tests) or none; the alpha test may clear one of them and
/// request the alpha channel mask (AFAIL = RGB_ONLY).
const FB: u8 = 1;
const ZW: u8 = 2;
const AMASK: u8 = 4;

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
        let rd = 1.0 / d as f64;
        let q = floor_div_r(cc, d, rd);
        let sq = floor_div_r(step, d, rd);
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

/// `floor_div(a, d)` (d > 0) with the reciprocal `rd = 1 / d`: the f64 estimate is corrected with
/// exact integer products, so the result is exact (the estimate is within one of it while
/// `|a| < 2^50`; larger values take the division).
#[inline(always)]
fn floor_div_r(a: i64, d: i64, rd: f64) -> i64 {
    if a.unsigned_abs() >= 1 << 50 {
        return floor_div(a, d);
    }
    let mut q = (a as f64 * rd) as i64;
    while q * d > a {
        q -= 1;
    }
    while (q + 1) * d <= a {
        q += 1;
    }
    q
}

/// Covered pixel range [lo, hi] of the current row (same values as the reference's divisions).
#[inline(always)]
fn bounds(sc0: i64, sc2: i64, e: &[Edge; 3]) -> (i64, i64) {
    let mut lo = sc0;
    let mut hi = sc2;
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

/// Row buffers and per-triangle x address tables (kept between triangles).
#[derive(Default, Clone)]
pub(super) struct Bufs {
    fl: Vec<u8>,
    fa: Vec<u32>,
    za: Vec<u32>,
    zv: Vec<u32>,
    cols: Vec<u32>,
    fog: Vec<u32>,
    uu: Vec<i32>,
    vv: Vec<i32>,
    tb: Vec<u32>,
    xf: Vec<u32>,
    xz: Vec<u32>,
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

/// Texels of a row from a decoded texture (`TexKind::Lin`), as `sample`; pixels without any
/// write bit are skipped.
#[inline(never)]
fn lin_row<const LIN: bool, const WS: u32, const WT: u32>(t: &TexCtx, lin: &[u32], uu: &[i32], vv: &[i32], fl: &[u8], tb: &mut [u32]) {
    let n = tb.len();
    let (uu, vv, fl) = (&uu[..n], &vv[..n], &fl[..n]);
    let at = |x: i32, y: i32| lin[(((y as u32) << t.tws) | x as u32) as usize];
    let wx = |k: i32| wrap_m::<WS>(k, t.wms, t.w, t.minu, t.maxu);
    let wy = |k: i32| wrap_m::<WT>(k, t.wmt, t.h, t.minv, t.maxv);
    for i in 0..n {
        if fl[i] == 0 {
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

/// Texels of a row (pixels with a write bit).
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
        if fl[i] != 0 {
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
    for (f, &s) in fl.iter_mut().zip(src) {
        if *f != 0 && !atest(c.atst, (s >> 24) as i32, c.aref) {
            *f = match c.afail {
                0 => 0,
                1 => *f & !ZW,
                2 => *f & !FB,
                _ => (*f & !ZW) | AMASK,
            };
        }
    }
}

/// Unit mask of an address in format `fmt` (16-bit formats address halfwords).
const fn umask(fmt: u8) -> u32 {
    if fmt == FMT16 {
        (VRAM_WORDS as u32) * 2 - 1
    } else {
        VRAM_WORDS as u32 - 1
    }
}

/// Depth values of a row and, with `ZT`, the depth test (clearing the flags of failing pixels).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn depth_row<const ZF: u8, const ZT: bool>(vram: &Vram, zb: u32, xz: &[u32], zv: &mut [u32], mut z: f64, zsx: f64, zmax: f64, gequal: bool, fl: &mut [u8]) {
    let n = zv.len();
    let (xz, fl) = (&xz[..n], &mut fl[..n]);
    for i in 0..n {
        let zi = clz(z, zmax);
        z += zsx;
        zv[i] = zi;
        if !ZT || fl[i] == 0 {
            continue;
        }
        let a = zb.wrapping_add(xz[i]) & umask(ZF);
        let zd = match ZF {
            FMT16 => (vram[(a >> 1) as usize] >> ((a & 1) << 4)) & 0xFFFF,
            FMT24 => vram[a as usize] & 0xFF_FFFF,
            _ => vram[a as usize],
        };
        let pass = if gequal { zi >= zd } else { zi > zd };
        if !pass {
            fl[i] = 0;
        }
    }
}

/// Depth writes of a row (pixels with `ZW`).
#[inline(never)]
fn zwrite_row<const ZF: u8>(vram: &mut Vram, zb: u32, xz: &[u32], zv: &[u32], fl: &[u8]) {
    let n = zv.len();
    let (xz, fl) = (&xz[..n], &fl[..n]);
    for i in 0..n {
        if fl[i] & ZW == 0 {
            continue;
        }
        let (a, z) = (zb.wrapping_add(xz[i]) & umask(ZF), zv[i]);
        match ZF {
            FMT16 => {
                let w = (a >> 1) as usize;
                let s = (a & 1) << 4;
                vram[w] = (vram[w] & !(0xFFFF << s)) | ((z & 0xFFFF) << s);
            }
            FMT24 => {
                let w = a as usize;
                vram[w] = (vram[w] & 0xFF00_0000) | (z & 0xFF_FFFF);
            }
            _ => vram[a as usize] = z,
        }
    }
}

/// Destination alpha test of a row (clearing the flags of failing pixels), as `plot` (not for
/// 24-bit frames).
fn date_row<const F16: bool>(c: &DrawCtx, vram: &Vram, fb: u32, xf: &[u32], fl: &mut [u8]) {
    for (f, &x) in fl.iter_mut().zip(xf) {
        let bit = if F16 {
            let a = fb.wrapping_add(x) & umask(FMT16);
            (vram[(a >> 1) as usize] >> ((a & 1) << 4)) & 0x8000 != 0
        } else {
            vram[(fb.wrapping_add(x) & umask(FMT32)) as usize] >> 31 != 0
        };
        if bit != c.datm {
            *f = 0;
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
/// (pixels with `FB`).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn color_row<const FMT: u8>(c: &DrawCtx, vram: &mut Vram, py: i32, lo: i32, fb: u32, xf: &[u32], src: &[u32], fl: &[u8]) {
    let n = src.len();
    let (xf, fl) = (&xf[..n], &fl[..n]);
    let dim = &c.dimx[(py & 3) as usize];
    for i in 0..n {
        if fl[i] & FB == 0 {
            continue;
        }
        let s = src[i];
        let (mut r, mut g, mut b, a) = ((s & 0xFF) as i32, ((s >> 8) & 0xFF) as i32, ((s >> 16) & 0xFF) as i32, (s >> 24) as i32);
        let fbmsk = if fl[i] & AMASK != 0 { c.fbmsk | 0xFF00_0000 } else { c.fbmsk };
        let a_ = fb.wrapping_add(xf[i]) & umask(FMT);
        let rd = |vram: &Vram| {
            if FMT == FMT16 {
                (vram[(a_ >> 1) as usize] >> ((a_ & 1) << 4)) & 0xFFFF
            } else {
                vram[a_ as usize]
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
            let w = (a_ >> 1) as usize;
            let sh = (a_ & 1) << 4;
            vram[w] = (vram[w] & !(0xFFFF << sh)) | ((out & 0xFFFF) << sh);
        } else {
            let c32 = (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (ao << 24);
            let m = if FMT == FMT24 { fbmsk | 0xFF00_0000 } else { fbmsk };
            let w = a_ as usize;
            vram[w] = if m == 0 { c32 } else { (c32 & !m) | (vram[w] & m) };
        }
    }
}

/// Addressing of a buffer for the rows of one triangle.
enum Addr<'a> {
    /// Separable layout: `xs[x - x0]` = `x_part(x)` for the triangle's x range.
    Sep(SepAddr<'a>, u32),
    /// Per-row absolute addresses.
    Rows(&'a Swizzle),
}

impl Addr<'_> {
    fn new<'a>(swz: &'a Swizzle, x0: u32, x1: u32, xs: &mut Vec<u32>) -> Addr<'a> {
        match swz.sep() {
            Some(sep) => {
                xs.clear();
                xs.extend((x0..=x1).map(|x| sep.x_part(x)));
                Addr::Sep(sep, x0)
            }
            None => Addr::Rows(swz),
        }
    }

    /// (base, per-pixel parts) of pixels `lo..lo + n` of row `py`.
    #[inline(always)]
    fn row<'b>(&self, bp: u32, bw: u32, py: u32, lo: u32, xs: &'b [u32], tmp: &'b mut [u32]) -> (u32, &'b [u32]) {
        match self {
            Addr::Sep(sep, x0) => {
                let k = (lo - x0) as usize;
                (sep.y_part(bp, bw, py), &xs[k..k + tmp.len()])
            }
            Addr::Rows(swz) => {
                let r = swz.row(bp, bw, py);
                for (i, a) in tmp.iter_mut().enumerate() {
                    *a = r.at(lo + i as u32);
                }
                (0, tmp)
            }
        }
    }
}

/// Draw a triangle row by row (see the module documentation). Returns the number of covered
/// pixels, or `None` (nothing drawn) if the staged order could be observable.
pub(super) fn tri_rows(c: &DrawCtx, pal: &[u32; 256], lin: &[u32], vram: &mut Vram, s: &TriSetup, b: &mut Bufs) -> Option<u64> {
    let ztest = c.zte && c.ztst >= 2;
    let zw = c.zwrite;
    let zuse = ztest || zw;
    let never = c.zte && c.ztst == 0;
    let tme = c.tme;
    // Pixel x range: covered pixels lie inside the vertices' bounding box and the scissor.
    let (xmin, xmax) = s.edges.iter().fold((i64::MAX, i64::MIN), |(a, b), e| (a.min(e.0), b.max(e.0)));
    let px0 = ((xmin + 15) >> 4).max(c.sc[0] as i64);
    let px1 = (xmax >> 4).min(c.sc[2] as i64);
    if px0 > px1 {
        return Some(0);
    }
    // Frame unit size must match the format (frames in a texture layout are left to the reference).
    if c.fb_swz.page_size() != if c.fmt == FMT16 { (64, 64) } else { (64, 32) } {
        return None;
    }
    let (x0, x1, y0, y1) = (px0 as u32, px1 as u32, s.ys.max(0) as u32, s.ye.max(0) as u32);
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
    // Flags are needed beyond "all pixels pass" when anything can reject or split pixels.
    let masked = ztest || date || atst;
    let varying = c.iip && !s.sx[..4].iter().all(|&g| g == 0.0);
    let zmax = c.zmax as f64;
    let gequal = c.ztst == 2;
    let (sc0, sc2) = (c.sc[0] as i64, c.sc[2] as i64);
    let mut edges = [Edge::new(s.edges[0], s.ys), Edge::new(s.edges[1], s.ys), Edge::new(s.edges[2], s.ys)];
    let mut total = 0u64;
    {
        let Bufs { fl, fa, za, zv, cols, fog, uu, vv, tb, xf, xz } = b;
        let fbaddr = Addr::new(c.fb_swz, x0, x1, xf);
        let zaddr = if zuse { Some(Addr::new(c.z_swz, x0, x1, xz)) } else { None };
        for py in s.ys..=s.ye {
            let (lo, hi) = bounds(sc0, sc2, &edges);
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
            if fl.len() < n {
                for v in [&mut *fa, &mut *za, &mut *zv, &mut *cols, &mut *fog, &mut *tb] {
                    v.resize(n, 0);
                }
                fl.resize(n, 0);
                uu.resize(n, 0);
                vv.resize(n, 0);
            }
            let fx = (lo * 16) as f64 - s.x0;
            let fy = (py * 16) as f64 - s.y0;
            let val = |k: usize| s.at0[k] + s.gx[k] * fx + s.gy[k] * fy;
            let (pyu, lou) = (py as u32, lo as u32);
            let fl = &mut fl[..n];
            fl.fill(FB | ZW);
            let (fbase, xfr) = fbaddr.row(c.fbp, c.fbw, pyu, lou, xf, &mut fa[..n]);
            if date {
                if c.fmt == FMT16 {
                    date_row::<true>(c, vram, fbase, xfr, fl);
                } else {
                    date_row::<false>(c, vram, fbase, xfr, fl);
                }
            }
            let mut zrow = (0, &[][..]);
            if let Some(za_) = &zaddr {
                zrow = za_.row(c.zbp, c.fbw, pyu, lou, xz, &mut za[..n]);
                let z = s.z0 + s.zgx * fx + s.zgy * fy;
                let (zb, xzr) = zrow;
                let zv = &mut zv[..n];
                match (c.zfmt, ztest) {
                    (FMT16, true) => depth_row::<FMT16, true>(vram, zb, xzr, zv, z, s.zsx, zmax, gequal, fl),
                    (FMT24, true) => depth_row::<FMT24, true>(vram, zb, xzr, zv, z, s.zsx, zmax, gequal, fl),
                    (_, true) => depth_row::<FMT32, true>(vram, zb, xzr, zv, z, s.zsx, zmax, gequal, fl),
                    (_, false) => depth_row::<FMT32, false>(vram, zb, xzr, zv, z, s.zsx, zmax, gequal, fl),
                }
            }
            // Colours.
            let row_col = [val(0), val(1), val(2), val(3)];
            let tb = &mut tb[..n];
            if tme {
                let mut vals = [0f64; 8];
                vals[5] = val(5);
                vals[6] = val(6);
                if !c.fst {
                    vals[7] = val(7);
                }
                coords_row(c, &vals, &s.sx, &mut uu[..n], &mut vv[..n]);
                texels_row(c, pal, vram, lin, &uu[..n], &vv[..n], fl, tb);
                if varying {
                    colors_row(row_col, [s.sx[0], s.sx[1], s.sx[2], s.sx[3]], &mut cols[..n]);
                    combine_var(c, &cols[..n], tb);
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
                for p in &mut fog[..n] {
                    *p = cl8(f) as u32;
                    f += s.sx[4];
                }
                fog_row(c, &fog[..n], tb);
            }
            if atst {
                atest_row(c, tb, fl);
            }
            if zw {
                let (zb, xzr) = zrow;
                let zv = &zv[..n];
                match c.zfmt {
                    FMT16 => zwrite_row::<FMT16>(vram, zb, xzr, zv, fl),
                    FMT24 => zwrite_row::<FMT24>(vram, zb, xzr, zv, fl),
                    _ => zwrite_row::<FMT32>(vram, zb, xzr, zv, fl),
                }
            }
            if simple_write {
                if masked {
                    write_row::<true>(c, vram, c.abe, fbase, xfr, tb, fl);
                } else {
                    write_row::<false>(c, vram, c.abe, fbase, xfr, tb, fl);
                }
            } else {
                match c.fmt {
                    FMT16 => color_row::<FMT16>(c, vram, py as i32, lo as i32, fbase, xfr, tb, fl),
                    FMT24 => color_row::<FMT24>(c, vram, py as i32, lo as i32, fbase, xfr, tb, fl),
                    _ => color_row::<FMT32>(c, vram, py as i32, lo as i32, fbase, xfr, tb, fl),
                }
            }
        }
    }
    Some(total)
}
