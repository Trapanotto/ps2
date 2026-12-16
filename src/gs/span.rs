//! Row-at-a-time ("span") pipeline for sprites in the fast path.
//!
//! Each row is processed in stages, each a tight loop with every per-primitive decision made
//! outside it: depth test (into a mask) and depth write, texel fetch (into a row buffer),
//! texture function with the constant sprite colour, then blend and frame buffer write.
//!
//! Exactness: the stages perform exactly the arithmetic of `sample_row` + `plot_fast`; only the
//! order of memory accesses within a row changes (all texel reads, then Z, then colour). The
//! caller guarantees that this cannot be observed: the texture does not overlap the frame or Z
//! buffer area the sprite writes, and the frame and Z areas do not overlap each other; within a
//! row every pixel has its own frame and Z address (see `Swizzle::sep`).

use super::draw::{ffloor, sprite_us, SpriteSpan};
use super::pixel::sample;
use super::pixel::*;
use super::texcache::block_span;
use super::vram::*;

/// C32 / C24 texel at word address `a`.
#[inline(always)]
fn texel32<const C24: bool>(t: &TexCtx, vram: &Vram, a: u32) -> u32 {
    let c = vram[a as usize & (VRAM_WORDS - 1)];
    if C24 {
        let c = c & 0xFF_FFFF;
        let al = if t.aem && c == 0 { 0 } else { t.ta0 };
        c | (al << 24)
    } else {
        c
    }
}

/// Frame and Z areas of the sprite rows do not overlap.
pub(super) fn fb_z_disjoint(c: &DrawCtx, x1: u32, y0: u32, y1: u32) -> bool {
    let fb = block_span(c.fb_swz, c.fbp, c.fbw, x1, y0, y1);
    let z = block_span(c.z_swz, c.zbp, c.fbw, x1, y0, y1);
    matches!((fb, z), (Some(a), Some(b)) if a.1 <= b.0 || b.1 <= a.0)
}

/// Per-column texel addressing of a sprite with a separable 32-bit texture layout.
struct SepCols {
    xt0: Vec<u32>,
    xt1: Vec<u32>,
    fu: Vec<u32>,
}

/// Fill `tb` with the filtered texels of one row (separable 32-bit texture).
#[inline(never)]
fn fetch_sep<const LIN: bool, const C24: bool>(t: &TexCtx, vram: &Vram, cols: &SepCols, bt0: u32, bt1: u32, fv: u32, tb: &mut [u32]) {
    let n = tb.len();
    let (xt0, xt1, fus) = (&cols.xt0[..n], &cols.xt1[..], &cols.fu[..]);
    if !LIN {
        for i in 0..n {
            tb[i] = texel32::<C24>(t, vram, bt0.wrapping_add(xt0[i]));
        }
        return;
    }
    let (xt1, fus) = (&xt1[..n], &fus[..n]);
    if fv == 0 {
        for i in 0..n {
            let (x0, x1) = (xt0[i], xt1[i]);
            let c0 = texel32::<C24>(t, vram, bt0.wrapping_add(x0));
            let c1 = texel32::<C24>(t, vram, bt0.wrapping_add(x1));
            tb[i] = bilinear4(fus[i], 0, c0, c1, 0, 0);
        }
    } else {
        for i in 0..n {
            let (x0, x1) = (xt0[i], xt1[i]);
            let tx = |b: u32, x: u32| texel32::<C24>(t, vram, b.wrapping_add(x));
            tb[i] = bilinear4(fus[i], fv, tx(bt0, x0), tx(bt0, x1), tx(bt1, x0), tx(bt1, x1));
        }
    }
}
/// Bilinear filtering of a magnified row, separably: every texel column k is first filtered
/// vertically, `V(k) = (16 - fv) * c(k, row0) + fv * c(k, row1)` (two channels per word, as in
/// `bilinear`), then every pixel combines `(16 - fu) * V(k) + fu * V(k + 1)`. By distributivity
/// these are exactly the integer sums `bilinear` forms (lanes stay <= 16 * 16 * 255 < 2^16), so
/// the results are identical; taps with weight 0 are read but contribute 0.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn fetch_vsep<const C24: bool>(
    t: &TexCtx,
    vram: &Vram,
    (kcol, j0): &(Vec<u32>, Vec<u32>),
    cols: &SepCols,
    bt0: u32,
    bt1: u32,
    fv: u32,
    vbuf: &mut Vec<(u32, u32)>,
    tb: &mut [u32],
) {
    const M: u32 = 0x00FF_00FF;
    vbuf.clear();
    let (w0, w1) = (16 - fv, fv);
    vbuf.extend(kcol.iter().map(|&x| {
        let c0 = texel32::<C24>(t, vram, bt0.wrapping_add(x));
        let c1 = texel32::<C24>(t, vram, bt1.wrapping_add(x));
        ((c0 & M) * w0 + (c1 & M) * w1, ((c0 >> 8) & M) * w0 + ((c1 >> 8) & M) * w1)
    }));
    let n = tb.len();
    let (j0, fus) = (&j0[..n], &cols.fu[..n]);
    for i in 0..n {
        let j = j0[i] as usize;
        let (fu, gu) = (fus[i], 16 - fus[i]);
        let (a, b) = (vbuf[j], vbuf[j + 1]);
        let rb = a.0 * gu + b.0 * fu;
        let ga = a.1 * gu + b.1 * fu;
        tb[i] = ((rb >> 8) & M) | (ga & !M);
    }
}

/// Texture function with a constant vertex colour, as in `plot_fast`; result packed RGBA
/// (every channel 0..=255).
fn combine_const(c: &DrawCtx, col: [i32; 4], tb: &mut [u32]) {
    let t = &c.tex;
    let [cr, cg, cb, ca] = col;
    // MODULATE with colour 0x80 is exact identity ((x * 128) >> 7 == x, x <= 255).
    let decal = t.tfx == 1 || (t.tfx == 0 && cr == 128 && cg == 128 && cb == 128 && (!t.tcc || ca == 128));
    if decal {
        if !t.tcc {
            for p in tb.iter_mut() {
                *p = (*p & 0xFF_FFFF) | ((ca as u32) << 24);
            }
        }
        return;
    }
    let tfx = t.tfx;
    let tcc = t.tcc;
    for p in tb.iter_mut() {
        let v = *p;
        let tr = (v & 0xFF) as i32;
        let tg = ((v >> 8) & 0xFF) as i32;
        let tb_ = ((v >> 16) & 0xFF) as i32;
        let ta = (v >> 24) as i32;
        let (r, g, b, a);
        match tfx {
            0 => {
                r = ((tr * cr) >> 7).min(255);
                g = ((tg * cg) >> 7).min(255);
                b = ((tb_ * cb) >> 7).min(255);
                a = if tcc { ((ta * ca) >> 7).min(255) } else { ca };
            }
            2 => {
                r = (((tr * cr) >> 7) + ca).min(255);
                g = (((tg * cg) >> 7) + ca).min(255);
                b = (((tb_ * cb) >> 7) + ca).min(255);
                a = if tcc { (ta + ca).min(255) } else { ca };
            }
            _ => {
                r = (((tr * cr) >> 7) + ca).min(255);
                g = (((tg * cg) >> 7) + ca).min(255);
                b = (((tb_ * cb) >> 7) + ca).min(255);
                a = if tcc { ta } else { ca };
            }
        }
        *p = r as u32 | (g as u32) << 8 | (b as u32) << 16 | (a as u32) << 24;
    }
}

/// Blend selector set (ALPHA register bits 0..7) that is read from the context at run time.
pub(super) const SEL_ANY: u32 = 0x100;

#[inline(always)]
fn sel3(s: u32, cs: i32, cd: i32) -> i32 {
    match s {
        0 => cs,
        1 => cd,
        _ => 0,
    }
}

/// Blend `src` (packed, channels 0..=255) with the frame buffer and write; pixels with
/// `ok[i] == false` are skipped when `ZT`. Same arithmetic as `plot_fast`.
#[inline(always)]
fn blend_write<const SEL: u32, const CLAMP: bool, const ZT: bool>(
    c: &DrawCtx,
    vram: &mut Vram,
    bf: u32,
    xf: &[u32],
    src: &[u32],
    ok: &[bool],
) {
    let sel = if SEL == SEL_ANY { c.ba | c.bb << 2 | c.bc << 4 | c.bd << 6 } else { SEL };
    let (ba, bb, bc, bd) = (sel & 3, (sel >> 2) & 3, (sel >> 4) & 3, (sel >> 6) & 3);
    let is = |x: u32, v: u32| (x == v) as i32;
    let kab = [is(ba, 0) - is(bb, 0), is(ba, 1) - is(bb, 1)];
    let kd = [is(bd, 0), is(bd, 1)];
    let kc = [is(bc, 0), is(bc, 1), (bc >= 2) as i32];
    let fba = c.fba << 24;
    let n = src.len();
    let (xf, ok) = (&xf[..n], &ok[..n]);
    let m = (VRAM_WORDS - 1) as u32;
    for i in 0..n {
        if ZT && !ok[i] {
            continue;
        }
        let fa = (bf.wrapping_add(xf[i]) & m) as usize;
        let s = src[i];
        let a = (s >> 24) as i32;
        if c.pabe && a < 0x80 {
            vram[fa] = s | fba;
            continue;
        }
        let dst = vram[fa];
        let da = (dst >> 24) as i32;
        let cc = if SEL == SEL_ANY {
            // Branch-free selection (one-hot weights).
            a * kc[0] + da * kc[1] + c.fix * kc[2]
        } else {
            match bc {
                0 => a,
                1 => da,
                _ => c.fix,
            }
        };
        let ch = |k: u32| {
            let cs = ((s >> k) & 0xFF) as i32;
            let cd = ((dst >> k) & 0xFF) as i32;
            let v = if SEL == SEL_ANY {
                // (A - B) and D as integer combinations of Cs and Cd: the same values as `sel3`.
                (((cs * kab[0] + cd * kab[1]) * cc) >> 7) + cs * kd[0] + cd * kd[1]
            } else {
                (((sel3(ba, cs, cd) - sel3(bb, cs, cd)) * cc) >> 7) + sel3(bd, cs, cd)
            };
            (if CLAMP { v.clamp(0, 255) } else { v & 0xFF }) as u32
        };
        vram[fa] = ch(0) | ch(8) << 8 | ch(16) << 16 | (s & 0xFF00_0000) | fba;
    }
}

fn write_row<const ZT: bool>(c: &DrawCtx, vram: &mut Vram, blend: bool, bf: u32, xf: &[u32], src: &[u32], ok: &[bool]) {
    if !blend {
        let fba = c.fba << 24;
        let m = (VRAM_WORDS - 1) as u32;
        let n = src.len();
        let (xf, ok) = (&xf[..n], &ok[..n]);
        for i in 0..n {
            if ZT && !ok[i] {
                continue;
            }
            vram[(bf.wrapping_add(xf[i]) & m) as usize] = src[i] | fba;
        }
        return;
    }
    let sel = c.ba | c.bb << 2 | c.bc << 4 | c.bd << 6;
    macro_rules! sels {
        ($($s:literal),*) => {
            match (sel, c.colclamp) {
                $(
                    ($s, true) => blend_write::<$s, true, ZT>(c, vram, bf, xf, src, ok),
                    ($s, false) => blend_write::<$s, false, ZT>(c, vram, bf, xf, src, ok),
                )*
                (_, true) => blend_write::<SEL_ANY, true, ZT>(c, vram, bf, xf, src, ok),
                (_, false) => blend_write::<SEL_ANY, false, ZT>(c, vram, bf, xf, src, ok),
            }
        };
    }
    // The selector sets the BIOS uses.
    sels!(0x44, 0x48, 0x58, 0x64, 0x68)
}

/// Draw a fast-path sprite (flags `f`, see `DrawCtx::fast_flags`) row by row. The caller checks
/// the overlap conditions in the module documentation and that the frame (and Z, if used)
/// layouts are separable.
pub(super) fn sprite_span(c: &DrawCtx, pal: &[u32; 256], vram: &mut Vram, s: &SpriteSpan, f: u32) -> bool {
    let tme = f & F_TME != 0;
    let lin = f & F_LIN != 0;
    let zt = f & F_ZTEST != 0;
    let zw = f & F_ZWRITE != 0;
    let blend = f & F_ABE != 0;
    let n = (s.px1 - s.px0 + 1) as usize;
    let m = (VRAM_WORDS - 1) as u32;
    let Some(fbs) = c.fb_swz.sep() else { return false };
    let zs = if zt || zw {
        match c.z_swz.sep() {
            Some(zs) if fb_z_disjoint(c, s.px1 as u32, s.py0 as u32, s.py1 as u32) => Some(zs),
            _ => return false,
        }
    } else {
        None
    };
    let t = &c.tex;
    let ui = if tme { sprite_us(s, n) } else { Vec::new() };
    if tme && !sprite_texture_disjoint(c, s, &ui, zs.is_some()) && !sprite_reads_before_writes(c, s, &ui, zw) {
        return false;
    }
    let xf: Vec<u32> = (s.px0..=s.px1).map(|x| fbs.x_part(x as u32)).collect();
    let xz: Vec<u32> = zs.map_or(Vec::new(), |zs| (s.px0..=s.px1).map(|x| zs.x_part(x as u32)).collect());
    let ts = if tme && f & F_T32 != 0 { t.swz.sep() } else { None };
    let mut cols = SepCols { xt0: Vec::new(), xt1: Vec::new(), fu: Vec::new() };
    if let Some(ts) = ts {
        for &u in &ui {
            let u = if lin { u - 8 } else { u };
            let k = u >> 4;
            cols.xt0.push(ts.x_part(wrap(k, t.wms, t.w, t.minu, t.maxu) as u32));
            if lin {
                cols.xt1.push(ts.x_part(wrap(k + 1, t.wms, t.w, t.minu, t.maxu) as u32));
                cols.fu.push((u & 15) as u32);
            }
        }
    }
    let c24 = t.kind == TexKind::C24;
    let all_fu0 = lin && cols.fu.iter().all(|&f| f == 0);
    // Magnification (no more texel columns than pixels): filter each texel column vertically
    // once per row (see `fetch_vsep`).
    let mut vsep: Option<(Vec<u32>, Vec<u32>)> = None;
    let mut vbuf: Vec<(u32, u32)> = Vec::new();
    if let Some(ts) = ts.filter(|_| lin && !all_fu0) {
        let ks: Vec<i32> = ui.iter().map(|&u| (u - 8) >> 4).collect();
        let (kmin, kmax) = ks.iter().fold((i32::MAX, i32::MIN), |(a, b), &k| (a.min(k), b.max(k)));
        let nk = (kmax as i64 - kmin as i64 + 2) as usize;
        if nk <= n + 1 {
            let kcol = (0..nk).map(|j| ts.x_part(wrap(kmin + j as i32, t.wms, t.w, t.minu, t.maxu) as u32)).collect();
            let j0 = ks.iter().map(|&k| (k - kmin) as u32).collect();
            vsep = Some((kcol, j0));
        }
    }
    let [cr, cg, cb, ca] = s.col;
    let cpack = cr as u32 | (cg as u32) << 8 | (cb as u32) << 16 | (ca as u32) << 24;
    let mut tb = vec![cpack; n];
    let mut ok = vec![true; n];
    let zv = s.z;
    let z24 = c.zfmt == FMT24;
    // Constant writes without a depth test do not depend on anything the sprite reads (the
    // buffers are disjoint, see above): fill them as rectangles, whole pages at a time.
    let (rx, ry) = ((s.px0 as u32, s.px1 as u32), (s.py0 as u32, s.py1 as u32));
    let fill_ok = c.scanmsk < 2;
    let mut z_done = false;
    if let Some(zs) = zs.filter(|_| zw && !zt && fill_ok) {
        fill_rect(vram, zs, c.zbp, c.fbw, rx, ry, zv, z24);
        z_done = true;
    }
    if fill_ok && !tme && !blend && !zt {
        fill_rect(vram, fbs, c.fbp, c.fbw, rx, ry, cpack | c.fba << 24, false);
        if z_done || zs.is_none() {
            return true;
        }
    }
    for py in s.py0..=s.py1 {
        if !c.row_ok(py) {
            continue;
        }
        // Depth test and write.
        if let Some(zs) = zs {
            let bz = zs.y_part(c.zbp, c.fbw, py as u32);
            if zt {
                for i in 0..n {
                    ok[i] = ztest_fast(c, vram, bz.wrapping_add(xz[i]) & m, zv);
                }
            }
            if zw && !z_done {
                for i in 0..n {
                    if zt && !ok[i] {
                        continue;
                    }
                    let za = (bz.wrapping_add(xz[i]) & m) as usize;
                    vram[za] = if z24 { (vram[za] & 0xFF00_0000) | (zv & 0xFF_FFFF) } else { zv };
                }
            }
        }
        // Texels.
        if tme {
            let vv = ffloor(s.v0 + s.dvdy * (py as i64 * 16 - s.y0) as f64);
            if let Some(ts) = ts {
                let v = if lin { vv - 8 } else { vv };
                let bt0 = ts.y_part(t.tbp, t.tbw, wrap(v >> 4, t.wmt, t.h, t.minv, t.maxv) as u32);
                let (mut bt1, mut fv) = (0, 0);
                if lin {
                    bt1 = ts.y_part(t.tbp, t.tbw, wrap((v >> 4) + 1, t.wmt, t.h, t.minv, t.maxv) as u32);
                    fv = (v & 15) as u32;
                }
                match (lin, c24) {
                    // Every tap weight but the first is zero: a plain copy.
                    (true, true) if all_fu0 && fv == 0 => fetch_sep::<false, true>(t, vram, &cols, bt0, 0, 0, &mut tb),
                    (true, false) if all_fu0 && fv == 0 => fetch_sep::<false, false>(t, vram, &cols, bt0, 0, 0, &mut tb),
                    (true, true) if vsep.is_some() => fetch_vsep::<true>(t, vram, vsep.as_ref().unwrap(), &cols, bt0, bt1, fv, &mut vbuf, &mut tb),
                    (true, false) if vsep.is_some() => fetch_vsep::<false>(t, vram, vsep.as_ref().unwrap(), &cols, bt0, bt1, fv, &mut vbuf, &mut tb),
                    (true, true) => fetch_sep::<true, true>(t, vram, &cols, bt0, bt1, fv, &mut tb),
                    (true, false) => fetch_sep::<true, false>(t, vram, &cols, bt0, bt1, fv, &mut tb),
                    (false, true) => fetch_sep::<false, true>(t, vram, &cols, bt0, bt1, fv, &mut tb),
                    (false, false) => fetch_sep::<false, false>(t, vram, &cols, bt0, bt1, fv, &mut tb),
                }
            } else {
                let trow = t.row(vv);
                for i in 0..n {
                    tb[i] = if lin {
                        sample_row::<true, false>(t, pal, vram, &trow, ui[i])
                    } else {
                        sample_row::<false, false>(t, pal, vram, &trow, ui[i])
                    };
                }
            }
            combine_const(c, s.col, &mut tb);
        }
        let bf = fbs.y_part(c.fbp, c.fbw, py as u32);
        if zt {
            write_row::<true>(c, vram, blend, bf, &xf, &tb, &ok);
        } else {
            write_row::<false>(c, vram, blend, bf, &xf, &tb, &ok);
        }
    }
    true
}

/// Range of texel coordinates `wrap` produces for raw coordinates `lo..=hi`.
fn wrapped_range(lo: i32, hi: i32, mode: u32, size: i32, min: i32, max: i32) -> (i32, i32) {
    match mode {
        0 if lo >= 0 && hi < size => (lo, hi),
        0 => (0, size - 1),
        // Clamps are monotonic.
        1 | 2 => (wrap(lo, mode, size, min, max), wrap(hi, mode, size, min, max)),
        _ => (0, 1023),
    }
}

/// The texels the sprite samples (from its actual u range `ui` and v range) lie in memory the
/// sprite does not write.
fn sprite_texture_disjoint(c: &DrawCtx, s: &SpriteSpan, ui: &[i32], zuse: bool) -> bool {
    let t = &c.tex;
    // Texel index range of the taps with a non-zero weight (bilinear: k and, if the fraction
    // is not 0, k + 1 of u - 8). Zero-weight taps may be read but cannot change the result.
    let range = |it: &mut dyn Iterator<Item = i32>| {
        it.fold((i32::MAX, i32::MIN), |(lo, hi), raw| {
            if t.linear {
                let r = raw - 8;
                (lo.min(r >> 4), hi.max((r >> 4) + (r & 15 != 0) as i32))
            } else {
                (lo.min(raw >> 4), hi.max(raw >> 4))
            }
        })
    };
    let (xa, xb) = range(&mut ui.iter().copied());
    let (ya, yb) = range(&mut (s.py0..=s.py1).map(|py| ffloor(s.v0 + s.dvdy * (py as i64 * 16 - s.y0) as f64)));
    let (_, xmax) = wrapped_range(xa, xb, t.wms, t.w, t.minu, t.maxu);
    let (ymin, ymax) = wrapped_range(ya, yb, t.wmt, t.h, t.minv, t.maxv);
    if xmax < 0 || ymin < 0 || ymax < ymin {
        return false;
    }
    let Some(tex) = block_span(t.swz, t.tbp, t.tbw, xmax as u32, ymin as u32, ymax as u32) else { return false };
    let overlaps = |r: Option<(u32, u32)>| r.map_or(true, |(a, b)| a < tex.1 && tex.0 < b);
    let (x1, y0, y1) = (s.px1 as u32, s.py0 as u32, s.py1 as u32);
    !(overlaps(block_span(c.fb_swz, c.fbp, c.fbw, x1, y0, y1)) || zuse && overlaps(block_span(c.z_swz, c.zbp, c.fbw, x1, y0, y1)))
}

/// `wrap` with the mode fixed at compile time (`M` < 4) or read at run time (`M` == 4).
#[inline(always)]
fn wrap_m<const M: u32>(c: i32, mode: u32, size: i32, min: i32, max: i32) -> i32 {
    wrap(c, if M == 4 { mode } else { M }, size, min, max)
}

/// Linear (cached) texture sample, same as `sample` for `TexKind::Lin`; `WS` / `WT`: wrap
/// modes (4 = from `t`).
#[inline(always)]
fn sample_lin<const LIN: bool, const WS: u32, const WT: u32>(t: &TexCtx, lin: &[u32], u: i32, v: i32) -> u32 {
    let at = |x: i32, y: i32| lin[(((y as u32) << t.tws) | x as u32) as usize];
    let wx = |k: i32| wrap_m::<WS>(k, t.wms, t.w, t.minu, t.maxu);
    let wy = |k: i32| wrap_m::<WT>(k, t.wmt, t.h, t.minv, t.maxv);
    if !LIN {
        return at(wx(u >> 4), wy(v >> 4));
    }
    let (u, v) = (u - 8, v - 8);
    let (u0, v0) = (u >> 4, v >> 4);
    let (x0, x1, y0, y1) = (wx(u0), wx(u0 + 1), wy(v0), wy(v0 + 1));
    bilinear4((u & 15) as u32, (v & 15) as u32, at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1))
}

/// `sample_lin` over a row (pixels with `ok`).
#[inline(always)]
fn lin_row<const LIN: bool, const WS: u32, const WT: u32>(t: &TexCtx, lin: &[u32], uu: &[i32], vv: &[i32], ok: &[bool], tb: &mut [u32]) {
    for i in 0..tb.len() {
        if ok[i] {
            tb[i] = sample_lin::<LIN, WS, WT>(t, lin, uu[i], vv[i]);
        }
    }
}

/// Texture function with per-pixel colours `cols` (packed, channels 0..=255), as `plot_fast`.
fn combine_var(c: &DrawCtx, cols: &[u32], tb: &mut [u32]) {
    let t = &c.tex;
    let (tfx, tcc) = (t.tfx, t.tcc);
    for (p, &cv) in tb.iter_mut().zip(cols) {
        let v = *p;
        let ch = |x: u32, k: u32| ((x >> k) & 0xFF) as i32;
        let (cr, cg, cb, ca) = (ch(cv, 0), ch(cv, 8), ch(cv, 16), ch(cv, 24));
        let (tr, tg, tb_, ta) = (ch(v, 0), ch(v, 8), ch(v, 16), ch(v, 24));
        let (r, g, b, a);
        match tfx {
            0 => {
                r = ((tr * cr) >> 7).min(255);
                g = ((tg * cg) >> 7).min(255);
                b = ((tb_ * cb) >> 7).min(255);
                a = if tcc { ((ta * ca) >> 7).min(255) } else { ca };
            }
            1 => {
                r = tr;
                g = tg;
                b = tb_;
                a = if tcc { ta } else { ca };
            }
            2 => {
                r = (((tr * cr) >> 7) + ca).min(255);
                g = (((tg * cg) >> 7) + ca).min(255);
                b = (((tb_ * cb) >> 7) + ca).min(255);
                a = if tcc { (ta + ca).min(255) } else { ca };
            }
            _ => {
                r = (((tr * cr) >> 7) + ca).min(255);
                g = (((tg * cg) >> 7) + ca).min(255);
                b = (((tb_ * cb) >> 7) + ca).min(255);
                a = if tcc { ta } else { ca };
            }
        }
        *p = r as u32 | (g as u32) << 8 | (b as u32) << 16 | (a as u32) << 24;
    }
}

/// Row buffers of `tri_span`.
#[derive(Default)]
struct TriBufs {
    ok: Vec<bool>,
    xf: Vec<u32>,
    uu: Vec<i32>,
    vv: Vec<i32>,
    cols: Vec<u32>,
    tb: Vec<u32>,
}

thread_local! {
    static TRI_BUFS: std::cell::RefCell<TriBufs> = std::cell::RefCell::new(TriBufs::default());
}

/// Depth stage of a triangle row: `ok[i]` = pixel i passes the test; Z written for those.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn tri_depth_row(c: &DrawCtx, vram: &mut Vram, zs: SepAddr, bz: u32, lo: u32, mut z: f64, zsx: f64, zt: bool, zw: bool, ok: &mut [bool]) {
    let m = (VRAM_WORDS - 1) as u32;
    let z24 = c.zfmt == FMT24;
    for (i, ok) in ok.iter_mut().enumerate() {
        let zi = (z as u32).min(c.zmax);
        z += zsx;
        let za = (bz.wrapping_add(zs.x_part(lo + i as u32)) & m) as usize;
        if zt && !ztest_fast(c, vram, za as u32, zi) {
            *ok = false;
            continue;
        }
        if zw {
            vram[za] = if z24 { (vram[za] & 0xFF00_0000) | (zi & 0xFF_FFFF) } else { zi };
        }
    }
}

/// Gouraud colours of a row (packed), stepping exactly like `tri_fast`.
#[inline(never)]
fn tri_colors_row(mut v: [f64; 4], sx: &[f64], cols: &mut [u32]) {
    use super::draw::cl8;
    for p in cols.iter_mut() {
        *p = cl8(v[0]) as u32 | (cl8(v[1]) as u32) << 8 | (cl8(v[2]) as u32) << 16 | (cl8(v[3]) as u32) << 24;
        for k in 0..4 {
            v[k] += sx[k];
        }
    }
}

/// Integer texture coordinates (1/16 texel) of a row, stepping exactly like `tri_fast`.
#[inline(never)]
fn tri_coords_row(c: &DrawCtx, vals: &[f64; 8], sx: &[f64; 8], uu: &mut [i32], vv: &mut [i32]) {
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
        // q + 0.0 == q: the same reciprocal for the whole row.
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

/// Texels of a row (pixels with `ok`).
#[inline(never)]
fn tri_texels_row(c: &DrawCtx, pal: &[u32; 256], vram: &Vram, lin: &[u32], uu: &[i32], vv: &[i32], ok: &[bool], tb: &mut [u32]) {
    let t = &c.tex;
    let n = tb.len();
    let (uu, vv, ok) = (&uu[..n], &vv[..n], &ok[..n]);
    match (t.kind == TexKind::Lin, t.linear) {
        (true, lin_f) => {
            macro_rules! go {
                ($l:literal) => {
                    match (t.wms, t.wmt) {
                        (0, 0) => lin_row::<$l, 0, 0>(t, lin, uu, vv, ok, tb),
                        (1, 1) => lin_row::<$l, 1, 1>(t, lin, uu, vv, ok, tb),
                        (0, 1) => lin_row::<$l, 0, 1>(t, lin, uu, vv, ok, tb),
                        (1, 0) => lin_row::<$l, 1, 0>(t, lin, uu, vv, ok, tb),
                        _ => lin_row::<$l, 4, 4>(t, lin, uu, vv, ok, tb),
                    }
                };
            }
            if lin_f {
                go!(true)
            } else {
                go!(false)
            }
        }
        _ => {
            for i in 0..n {
                if ok[i] {
                    tb[i] = sample(t, pal, vram, lin, uu[i], vv[i]);
                }
            }
        }
    }
}

/// Triangle in the fast path, row by row in stages (see the module documentation; the same
/// overlap conditions apply, except that a cached texture (`TexKind::Lin`) is a copy and never
/// overlaps). Attributes are stepped with exactly the f64 sequence of `tri_fast`. Returns `None`
/// (nothing drawn) if the conditions do not hold.
pub(super) fn tri_span(c: &DrawCtx, pal: &[u32; 256], lin: &[u32], vram: &mut Vram, s: &super::draw::TriSetup, f: u32) -> Option<u64> {
    use super::draw::{cl8, tri_row_bounds};
    let tme = f & F_TME != 0;
    let zt = f & F_ZTEST != 0;
    let zw = f & F_ZWRITE != 0;
    let blend = f & F_ABE != 0;
    let fbs = c.fb_swz.sep()?;
    let zs = if zt || zw { Some(c.z_swz.sep()?) } else { None };
    let (x1, y0, y1) = (c.sc[2].max(0) as u32, s.ys.max(0) as u32, s.ye.max(0) as u32);
    if zs.is_some() && !fb_z_disjoint(c, x1, y0, y1) {
        return None;
    }
    let t = &c.tex;
    let cached = t.kind == TexKind::Lin;
    if tme && !cached && !super::draw::texture_disjoint_rect(c, x1, y0, y1, zs.is_some()) {
        return None;
    }
    // Gouraud colours with zero x gradients (adding +-0.0 does not change a value; cl8 maps
    // +0.0 and -0.0 alike) are constant along each row.
    let const_col = s.sx[..4].iter().all(|&g| g == 0.0);
    TRI_BUFS.with(|b| {
        let b = &mut *b.borrow_mut();
        let mut total = 0u64;
        for py in s.ys..=s.ye {
            if !c.row_ok(py as i32) {
                continue;
            }
            let (lo, hi) = tri_row_bounds(c, &s.edges, py);
            if lo > hi {
                continue;
            }
            let n = (hi - lo + 1) as usize;
            total += n as u64;
            if b.ok.len() < n {
                for v in [&mut b.xf, &mut b.cols, &mut b.tb] {
                    v.resize(n, 0);
                }
                b.uu.resize(n, 0);
                b.vv.resize(n, 0);
                b.ok.resize(n, true);
            }
            let fx = (lo * 16) as f64 - s.x0;
            let fy = (py * 16) as f64 - s.y0;
            let mut vals = [0f64; 8];
            for k in 0..8 {
                vals[k] = s.at0[k] + s.gx[k] * fx + s.gy[k] * fy;
            }
            let ok = &mut b.ok[..n];
            ok.fill(true);
            if let Some(zs) = zs {
                let bz = zs.y_part(c.zbp, c.fbw, py as u32);
                let z = s.z0 + s.zgx * fx + s.zgy * fy;
                tri_depth_row(c, vram, zs, bz, lo as u32, z, s.zsx, zt, zw, ok);
            }
            let cols = &mut b.cols[..n];
            if c.iip && !const_col {
                tri_colors_row([vals[0], vals[1], vals[2], vals[3]], &s.sx[..4], cols);
            } else {
                cols.fill(cl8(vals[0]) as u32 | (cl8(vals[1]) as u32) << 8 | (cl8(vals[2]) as u32) << 16 | (cl8(vals[3]) as u32) << 24);
            }
            let tb = &mut b.tb[..n];
            if tme {
                tri_coords_row(c, &vals, &s.sx, &mut b.uu[..n], &mut b.vv[..n]);
                tri_texels_row(c, pal, vram, lin, &b.uu, &b.vv, &b.ok, tb);
                if c.iip && !const_col {
                    combine_var(c, &b.cols[..n], tb);
                } else {
                    let cv = b.cols[0];
                    combine_const(c, [0, 8, 16, 24].map(|k| ((cv >> k) & 0xFF) as i32), tb);
                }
            } else {
                tb.copy_from_slice(&b.cols[..n]);
            }
            let xf = &mut b.xf[..n];
            for (i, p) in xf.iter_mut().enumerate() {
                *p = fbs.x_part((lo + i as i64) as u32);
            }
            let bf = fbs.y_part(c.fbp, c.fbw, py as u32);
            if zt {
                write_row::<true>(c, vram, blend, bf, &b.xf[..n], &b.tb[..n], &b.ok[..n]);
            } else {
                write_row::<false>(c, vram, blend, bf, &b.xf[..n], &b.tb[..n], &b.ok[..n]);
            }
        }
        Some(total)
    })
}

/// Write `val` to every pixel x in `rx`, y in `ry` (inclusive) of a 32-bit layout buffer
/// (`keep_top`: only the low 24 bits, keeping each word's top byte, as Z24 writes do). Pages
/// covered completely are one contiguous range of 2048 words.
fn fill_rect(vram: &mut Vram, sep: SepAddr, bp: u32, bw: u32, rx: (u32, u32), ry: (u32, u32), val: u32, keep_top: bool) {
    let m = sep.mask();
    let put = |w: &mut u32| *w = if keep_top { (*w & 0xFF00_0000) | (val & 0xFF_FFFF) } else { val };
    for pgy in ry.0 >> 5..=ry.1 >> 5 {
        let (y0, y1) = (ry.0.max(pgy << 5), ry.1.min((pgy << 5) + 31));
        for pgx in rx.0 >> 6..=rx.1 >> 6 {
            let (x0, x1) = (rx.0.max(pgx << 6), rx.1.min((pgx << 6) + 63));
            let base = (sep.y_part(bp, bw, pgy << 5).wrapping_add(sep.x_part(pgx << 6)) & m) as usize;
            if x1 - x0 == 63 && y1 - y0 == 31 && base % 2048 == 0 && base + 2048 <= VRAM_WORDS {
                vram[base..base + 2048].iter_mut().for_each(put);
                continue;
            }
            for y in y0..=y1 {
                let b = sep.y_part(bp, bw, y);
                for x in x0..=x1 {
                    put(&mut vram[(b.wrapping_add(sep.x_part(x)) & m) as usize]);
                }
            }
        }
    }
}

/// Texel index range (lo, hi) of the taps with a non-zero weight for raw coordinates `raws`
/// (1/16 texel; bilinear: k and, if the fraction is not 0, k + 1 of raw - 8).
fn tap_range(linear: bool, raws: impl Iterator<Item = i32>) -> (i32, i32) {
    raws.fold((i32::MAX, i32::MIN), |(lo, hi), raw| {
        if linear {
            let r = raw - 8;
            (lo.min(r >> 4), hi.max((r >> 4) + (r & 15 != 0) as i32))
        } else {
            (lo.min(raw >> 4), hi.max(raw >> 4))
        }
    })
}

/// Finer check than `sprite_texture_disjoint` for a sprite whose texels may lie in memory it
/// writes: per 8 KB page (block range), every texel the sprite reads at pixel row r (with a
/// non-zero weight) must lie in a page whose writes all happen at pixel rows < r. Then the
/// texel has its final value before row r in both the per-pixel order and the span order
/// (which differs only within a row, and fills constant Z pages up front — those pages also
/// reach their final contents before row r).
fn sprite_reads_before_writes(c: &DrawCtx, s: &SpriteSpan, ui: &[i32], zw: bool) -> bool {
    let t = &c.tex;
    // Written pages: (block start, first row, last row).
    let mut written: Vec<(u32, i32, i32)> = Vec::new();
    let mut ok = true;
    let mut add = |swz: &Swizzle, bp: u32| {
        let (pw, ph) = swz.page_size();
        let ppr = (c.fbw << 6) / pw;
        for r in s.py0..=s.py1 {
            for col in s.px0 as u32 / pw..=s.px1 as u32 / pw {
                let blk = bp + (col + (r as u32 / ph) * ppr) * 32;
                if blk + 32 > 0x4000 {
                    ok = false;
                }
                match written.iter_mut().find(|w| w.0 == blk) {
                    Some(w) => w.2 = r,
                    None => written.push((blk, r, r)),
                }
            }
        }
    };
    add(c.fb_swz, c.fbp);
    if zw {
        add(c.z_swz, c.zbp);
    }
    if !ok {
        return false;
    }
    let (xa, xb) = tap_range(t.linear, ui.iter().copied());
    let (xmin, xmax) = wrapped_range(xa, xb, t.wms, t.w, t.minu, t.maxu);
    let (tpw, tph) = t.swz.page_size();
    let tppr = ((t.tbw << 6) / tpw).max(1);
    if xmin < 0 {
        return false;
    }
    for r in s.py0..=s.py1 {
        let vv = ffloor(s.v0 + s.dvdy * (r as i64 * 16 - s.y0) as f64);
        let (ya, yb) = tap_range(t.linear, std::iter::once(vv));
        let (ymin, ymax) = wrapped_range(ya, yb, t.wmt, t.h, t.minv, t.maxv);
        if ymin < 0 {
            return false;
        }
        for prow in ymin as u32 / tph..=ymax as u32 / tph {
            for pcol in xmin as u32 / tpw..=xmax as u32 / tpw {
                let blk = t.tbp + (pcol + prow * tppr) * 32;
                if blk + 32 > 0x4000 {
                    return false;
                }
                // Block ranges [blk, blk + 32) and [w.0, w.0 + 32) overlap.
                if written.iter().any(|w| blk < w.0 + 32 && w.0 < blk + 32 && w.2 >= r) {
                    return false;
                }
            }
        }
    }
    true
}
