//! Per-pixel pipeline: texture sampling + texture function, fog, alpha test, destination alpha
//! test, depth test, alpha blending, dithering, color clamp and masked framebuffer writes.

use super::regs::expand16;
use super::vram::*;

/// The local memory as a fixed-size array: indices masked with `VRAM_WORDS - 1` need no bounds
/// checks (addresses from `Swizzle` are already within range, the masks are no-ops).
pub(super) type Vram = [u32; VRAM_WORDS];
const WM: usize = VRAM_WORDS - 1;

#[inline(always)]
fn w32(m: &Vram, a: u32) -> u32 {
    m[a as usize & WM]
}

pub(super) const FMT32: u8 = 0;
pub(super) const FMT24: u8 = 1;
pub(super) const FMT16: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TexKind {
    C32,
    C24,
    C16,
    I8,
    I4,
    I8H,
    I4HL,
    I4HH,
    /// Decoded copy in the texture cache (`texcache`): texel (x, y) = `lin[(y << tws) | x]`.
    Lin,
}

#[derive(Clone)]
pub(super) struct TexCtx {
    /// TEX0 value (cache key).
    pub tex0: u64,
    /// log2 of the width (`Lin` indexing).
    pub tws: u32,
    pub swz: &'static Swizzle,
    pub tbp: u32,
    pub tbw: u32,
    pub kind: TexKind,
    pub w: i32,
    pub h: i32,
    pub wms: u32,
    pub wmt: u32,
    pub minu: i32,
    pub maxu: i32,
    pub minv: i32,
    pub maxv: i32,
    pub tcc: bool,
    pub tfx: u32,
    pub ta0: u32,
    pub ta1: u32,
    pub aem: bool,
    pub linear: bool,
}

/// Everything the per-pixel pipeline needs, decoded once per primitive.
#[derive(Clone)]
pub(super) struct DrawCtx {
    pub fb_swz: &'static Swizzle,
    pub fbp: u32,
    pub fbw: u32,
    pub fmt: u8,
    pub fbmsk: u32,
    pub z_swz: &'static Swizzle,
    pub zbp: u32,
    pub zfmt: u8,
    pub zmax: u32,
    pub zte: bool,
    pub ztst: u32,
    pub zwrite: bool,
    pub ate: bool,
    pub atst: u32,
    pub aref: i32,
    pub afail: u32,
    pub date: bool,
    pub datm: bool,
    pub abe: bool,
    pub ba: u32,
    pub bb: u32,
    pub bc: u32,
    pub bd: u32,
    pub fix: i32,
    pub pabe: bool,
    pub fba: u32,
    pub colclamp: bool,
    pub dither: bool,
    pub dimx: [[i32; 4]; 4],
    pub fge: bool,
    pub fogcol: [i32; 3],
    pub tme: bool,
    pub fst: bool,
    pub iip: bool,
    pub tex: TexCtx,
    pub tw16: f64,
    pub th16: f64,
    /// Scissor rectangle (inclusive) in window pixels: x0, y0, x1, y1.
    pub sc: [i32; 4],
    pub ofx: i32,
    pub ofy: i32,
    /// SCANMSK: 0/1 none, 2 skip even rows, 3 skip odd rows.
    pub scanmsk: u32,
}

impl DrawCtx {
    #[inline(always)]
    pub fn row_ok(&self, y: i32) -> bool {
        match self.scanmsk {
            2 => y & 1 != 0,
            3 => y & 1 == 0,
            _ => true,
        }
    }
}

#[inline(always)]
pub(super) fn wrap(c: i32, mode: u32, size: i32, min: i32, max: i32) -> i32 {
    match mode {
        0 => c & (size - 1),
        1 => c.max(0).min(size - 1),
        2 => c.max(min).min(max),
        _ => (c & min) | max,
    }
}

/// Texel value at unit address `a` (from the texture's swizzle), resolved to RGBA32.
#[inline(always)]
fn texel(t: &TexCtx, pal: &[u32; 256], vram: &Vram, a: u32) -> u32 {
    match t.kind {
        TexKind::C32 => w32(vram, a),
        TexKind::C24 => {
            let c = w32(vram, a) & 0xFF_FFFF;
            let al = if t.aem && c == 0 { 0 } else { t.ta0 };
            c | (al << 24)
        }
        TexKind::C16 => {
            let c = (vram[(a >> 1) as usize & WM] >> ((a & 1) << 4)) & 0xFFFF;
            expand16(c, t.ta0, t.ta1, t.aem)
        }
        TexKind::I8 => pal[((vram[(a >> 2) as usize & WM] >> ((a & 3) << 3)) & 0xFF) as usize],
        TexKind::I4 => pal[((vram[(a >> 3) as usize & WM] >> ((a & 7) << 2)) & 0xF) as usize],
        TexKind::I8H => pal[(w32(vram, a) >> 24) as usize],
        TexKind::I4HL => pal[((w32(vram, a) >> 24) & 0xF) as usize],
        TexKind::I4HH => pal[(w32(vram, a) >> 28) as usize],
        // Never addressed through VRAM (only `fetch` handles cached textures).
        TexKind::Lin => 0,
    }
}

/// Texel (x, y). The page geometry follows from the texel kind (C32/C24/I8H/I4HL/I4HH: 32-bit
/// layouts, C16: 16-bit, I8: PSMT8, I4: PSMT4), so each arm uses constant shifts.
#[inline(always)]
pub(super) fn fetch(t: &TexCtx, pal: &[u32; 256], vram: &Vram, lin: &[u32], x: i32, y: i32) -> u32 {
    let (x, y) = (x as u32, y as u32);
    match t.kind {
        TexKind::Lin => lin[((y << t.tws) | x) as usize],
        TexKind::C16 => texel(t, pal, vram, t.swz.addr_g::<6, 6, 7>(t.tbp, t.tbw, x, y)),
        TexKind::I8 => texel(t, pal, vram, t.swz.addr_g::<7, 6, 8>(t.tbp, t.tbw, x, y)),
        TexKind::I4 => texel(t, pal, vram, t.swz.addr_g::<7, 7, 9>(t.tbp, t.tbw, x, y)),
        _ => texel(t, pal, vram, t.swz.addr_g::<6, 5, 6>(t.tbp, t.tbw, x, y)),
    }
}

/// Bilinear blend with 4-bit fractions. `f(dx, dy)` fetches texel (x0 + dx, y0 + dy); texels
/// with zero weight are not fetched (with both fractions 0 the result is texel (0, 0) exactly).
#[inline(always)]
pub(super) fn bilinear(fu: u32, fv: u32, mut f: impl FnMut(bool, bool) -> u32) -> u32 {
    let c00 = f(false, false);
    if fu == 0 && fv == 0 {
        return c00;
    }
    let w00 = (16 - fu) * (16 - fv);
    let w10 = fu * (16 - fv);
    let w01 = (16 - fu) * fv;
    let w11 = fu * fv;
    // Two channels per multiply (R|B and G|A in 16-bit lanes): weights sum to 256 and
    // channels are <= 255, so every lane sum stays <= 0xFF00 and never carries.
    const M: u32 = 0x00FF_00FF;
    let mut rb = (c00 & M) * w00;
    let mut ga = ((c00 >> 8) & M) * w00;
    if fu != 0 {
        let c10 = f(true, false);
        rb += (c10 & M) * w10;
        ga += ((c10 >> 8) & M) * w10;
    }
    if fv != 0 {
        let c01 = f(false, true);
        rb += (c01 & M) * w01;
        ga += ((c01 >> 8) & M) * w01;
        if fu != 0 {
            let c11 = f(true, true);
            rb += (c11 & M) * w11;
            ga += ((c11 >> 8) & M) * w11;
        }
    }
    ((rb >> 8) & M) | (ga & !M)
}

/// Sample the texture at (u, v) given in 1/16 texel units.
#[inline(always)]
pub(super) fn sample(t: &TexCtx, pal: &[u32; 256], vram: &Vram, lin: &[u32], u: i32, v: i32) -> u32 {
    if !t.linear {
        let x = wrap(u >> 4, t.wms, t.w, t.minu, t.maxu);
        let y = wrap(v >> 4, t.wmt, t.h, t.minv, t.maxv);
        return fetch(t, pal, vram, lin, x, y);
    }
    let u = u - 8;
    let v = v - 8;
    let fu = (u & 15) as u32;
    let fv = (v & 15) as u32;
    let u0 = u >> 4;
    let v0 = v >> 4;
    let x0 = wrap(u0, t.wms, t.w, t.minu, t.maxu);
    let x1 = wrap(u0 + 1, t.wms, t.w, t.minu, t.maxu);
    let y0 = wrap(v0, t.wmt, t.h, t.minv, t.maxv);
    let y1 = wrap(v0 + 1, t.wmt, t.h, t.minv, t.maxv);
    bilinear(fu, fv, |dx, dy| fetch(t, pal, vram, lin, if dx { x1 } else { x0 }, if dy { y1 } else { y0 }))
}

/// One texture row pair for sampling at a fixed v (sprites): `sample_row` gives the same
/// result as `sample` with that v.
pub(super) struct TexRow<'a> {
    r0: RowAddr<'a>,
    r1: RowAddr<'a>,
    fv: u32,
}

impl TexCtx {
    #[inline(always)]
    pub fn row(&self, v: i32) -> TexRow<'static> {
        if !self.linear {
            let y = wrap(v >> 4, self.wmt, self.h, self.minv, self.maxv) as u32;
            let r = self.swz.row(self.tbp, self.tbw, y);
            return TexRow { r0: r, r1: r, fv: 0 };
        }
        let v = v - 8;
        let y0 = wrap(v >> 4, self.wmt, self.h, self.minv, self.maxv) as u32;
        let y1 = wrap((v >> 4) + 1, self.wmt, self.h, self.minv, self.maxv) as u32;
        TexRow {
            r0: self.swz.row(self.tbp, self.tbw, y0),
            r1: self.swz.row(self.tbp, self.tbw, y1),
            fv: (v & 15) as u32,
        }
    }
}

/// Texel `x` of a texture row; `T32`: the texture is C32/C24 with 32-bit page geometry.
#[inline(always)]
pub(super) fn row_texel<const T32: bool>(t: &TexCtx, pal: &[u32; 256], vram: &Vram, r: &RowAddr, x: u32) -> u32 {
    if T32 {
        let c = w32(vram, r.at32(x));
        if t.kind == TexKind::C24 {
            let c = c & 0xFF_FFFF;
            let al = if t.aem && c == 0 { 0 } else { t.ta0 };
            c | (al << 24)
        } else {
            c
        }
    } else {
        match t.kind {
            TexKind::C16 => texel(t, pal, vram, r.at_g::<6, 7>(x)),
            TexKind::I8 => texel(t, pal, vram, r.at_g::<7, 8>(x)),
            TexKind::I4 => texel(t, pal, vram, r.at_g::<7, 9>(x)),
            _ => texel(t, pal, vram, r.at_g::<6, 6>(x)),
        }
    }
}

#[inline(always)]
pub(super) fn sample_row<const LIN: bool, const T32: bool>(
    t: &TexCtx,
    pal: &[u32; 256],
    vram: &Vram,
    row: &TexRow,
    u: i32,
) -> u32 {
    if !LIN {
        let x = wrap(u >> 4, t.wms, t.w, t.minu, t.maxu);
        return row_texel::<T32>(t, pal, vram, &row.r0, x as u32);
    }
    let u = u - 8;
    let fu = (u & 15) as u32;
    let x0 = wrap(u >> 4, t.wms, t.w, t.minu, t.maxu) as u32;
    let x1 = wrap((u >> 4) + 1, t.wms, t.w, t.minu, t.maxu) as u32;
    bilinear(fu, row.fv, |dx, dy| {
        let r = if dy { &row.r1 } else { &row.r0 };
        row_texel::<T32>(t, pal, vram, r, if dx { x1 } else { x0 })
    })
}
#[inline(always)]
pub(super) fn atest(m: u32, a: i32, aref: i32) -> bool {
    match m {
        0 => false,
        1 => true,
        2 => a < aref,
        3 => a <= aref,
        4 => a == aref,
        5 => a >= aref,
        6 => a > aref,
        _ => a != aref,
    }
}

#[inline(always)]
fn blend1(c: &DrawCtx, cs: i32, cd: i32, cc: i32) -> i32 {
    let a = match c.ba {
        0 => cs,
        1 => cd,
        _ => 0,
    };
    let b = match c.bb {
        0 => cs,
        1 => cd,
        _ => 0,
    };
    let d = match c.bd {
        0 => cs,
        1 => cd,
        _ => 0,
    };
    (((a - b) * cc) >> 7) + d
}

#[inline(always)]
fn mask16(m: u32) -> u32 {
    ((m >> 3) & 0x1F) | (((m >> 11) & 0x1F) << 5) | (((m >> 19) & 0x1F) << 10) | ((m >> 31) << 15)
}

#[inline(always)]
fn rd_fb(fmt: u8, vram: &[u32], a: u32) -> u32 {
    if fmt == FMT16 {
        rd16(vram, a)
    } else {
        vram[a as usize]
    }
}

// ---- specialised pipeline -----------------------------------------------------------------
//
// `plot` handles every feature with runtime checks. Most primitives only use a few of them, so
// the rasterizers instantiate `plot_fast::<F>` for the feature set `F` of the primitive (see
// `DrawCtx::fast_flags`) and fall back to `plot` for everything else. Both produce identical
// results for the cases `plot_fast` accepts.

/// Texture mapping enabled.
pub(super) const F_TME: u32 = 1;
/// Bilinear filtering (only with `F_TME`).
pub(super) const F_LIN: u32 = 2;
/// Alpha blending enabled.
pub(super) const F_ABE: u32 = 4;
/// Depth test GEQUAL / GREATER.
pub(super) const F_ZTEST: u32 = 8;
/// Depth write.
pub(super) const F_ZWRITE: u32 = 16;
/// Texture is PSMCT32 / PSMCT24 (32-bit page geometry): constant-geometry texel addressing.
pub(super) const F_T32: u32 = 32;

/// Instantiate `$func::<F>($args)` for the runtime feature set `$flags` (0..32).
macro_rules! dispatch_flags {
    ($flags:expr, $func:ident $args:tt) => {
        dispatch_flags!(@arms $flags, $func, $args,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    (@arms $flags:expr, $func:ident, $args:tt, $($n:literal)*) => {
        match $flags {
            $( $n => dispatch_flags!(@call $func, $n, $args), )*
            _ => unreachable!(),
        }
    };
    (@call $func:ident, $n:literal, ($($a:expr),*)) => { $func::<$n>($($a),*) };
}
pub(super) use dispatch_flags;

impl DrawCtx {
    /// Feature set for `plot_fast`, or `None` if the primitive needs the generic `plot`.
    pub fn fast_flags(&self) -> Option<u32> {
        let zuse = self.zte && (self.ztst >= 2 || self.zwrite);
        let simple = self.fmt == FMT32
            && self.fb_swz.is32()
            && (!zuse || self.z_swz.is32())
            && self.fbmsk == 0
            && !self.fge
            && !self.date
            && !self.dither
            && !(self.ate && self.atst != 1)
            && !(self.zte && self.ztst == 0);
        if !simple {
            return None;
        }
        let mut f = 0;
        if self.tme {
            f |= F_TME;
            if self.tex.linear {
                f |= F_LIN;
            }
            if self.tex.swz.is32() && matches!(self.tex.kind, TexKind::C32 | TexKind::C24) {
                f |= F_T32;
            }
        }
        if self.abe {
            f |= F_ABE;
        }
        if self.zte && self.ztst >= 2 {
            f |= F_ZTEST;
        }
        if self.zwrite {
            f |= F_ZWRITE;
        }
        Some(f)
    }
}

/// Depth test of the fast path (32-bit Z layouts). With `F_ZTEST` the callers run it before
/// `plot_fast` and skip the pixel when it fails: nothing before the depth test has side effects
/// in the fast path (no alpha test), so testing first and sampling the texture only for
/// visible pixels gives the same result.
#[inline(always)]
pub(super) fn ztest_fast(c: &DrawCtx, vram: &Vram, za: u32, z: u32) -> bool {
    let d = vram[za as usize & WM];
    let zd = if c.zfmt == FMT24 { d & 0xFF_FFFF } else { d };
    if c.ztst == 2 {
        z >= zd
    } else {
        z > zd
    }
}

/// `plot` restricted to the feature set `F` (see `fast_flags`): CT32 framebuffer without
/// mask, no fog / alpha test / destination alpha test / dithering. `fa` and `za` are the
/// framebuffer and Z buffer addresses of the pixel (`za` is unused without Z features), `t`
/// the sampled texel (unused without `F_TME`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn plot_fast<const F: u32>(
    c: &DrawCtx,
    vram: &mut Vram,
    fa: u32,
    za: u32,
    z: u32,
    col: [i32; 4],
    t: u32,
) {
    let [mut r, mut g, mut b, mut a] = col;
    if F & F_TME != 0 {
        let tr = (t & 0xFF) as i32;
        let tg = ((t >> 8) & 0xFF) as i32;
        let tb = ((t >> 16) & 0xFF) as i32;
        let ta = (t >> 24) as i32;
        match c.tex.tfx {
            0 => {
                r = ((tr * r) >> 7).min(255);
                g = ((tg * g) >> 7).min(255);
                b = ((tb * b) >> 7).min(255);
                if c.tex.tcc {
                    a = ((ta * a) >> 7).min(255);
                }
            }
            1 => {
                r = tr;
                g = tg;
                b = tb;
                if c.tex.tcc {
                    a = ta;
                }
            }
            2 => {
                r = (((tr * r) >> 7) + a).min(255);
                g = (((tg * g) >> 7) + a).min(255);
                b = (((tb * b) >> 7) + a).min(255);
                if c.tex.tcc {
                    a = (ta + a).min(255);
                }
            }
            _ => {
                r = (((tr * r) >> 7) + a).min(255);
                g = (((tg * g) >> 7) + a).min(255);
                b = (((tb * b) >> 7) + a).min(255);
                if c.tex.tcc {
                    a = ta;
                }
            }
        }
    }
    // Z is a 32-bit layout here (PSMZ32 / PSMZ24, see `fast_flags`). The depth test was done
    // by the caller (`ztest_fast`).
    let zi = za as usize & WM;
    if F & F_ZWRITE != 0 {
        vram[zi] = if c.zfmt == FMT24 { (vram[zi] & 0xFF00_0000) | (z & 0xFF_FFFF) } else { z };
    }
    let i = fa as usize & WM;
    if F & F_ABE != 0 && (!c.pabe || a >= 0x80) {
        let dst = vram[i];
        let dr = (dst & 0xFF) as i32;
        let dg = ((dst >> 8) & 0xFF) as i32;
        let db = ((dst >> 16) & 0xFF) as i32;
        let da = (dst >> 24) as i32;
        let cc = match c.bc {
            0 => a,
            1 => da,
            _ => c.fix,
        };
        r = blend1(c, r, dr, cc);
        g = blend1(c, g, dg, cc);
        b = blend1(c, b, db, cc);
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
    vram[i] = (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (ao << 24);
}

/// Shade and write one pixel. (x, y) must already be inside the scissor rectangle.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn plot(
    c: &DrawCtx,
    pal: &[u32; 256],
    vram: &mut [u32],
    x: i32,
    y: i32,
    z: u32,
    col: [i32; 4],
    fog: i32,
    u: i32,
    v: i32,
) {
    let [mut r, mut g, mut b, mut a] = col;
    if c.tme {
        let t = sample(&c.tex, pal, (&vram[..]).try_into().unwrap(), &[], u, v);
        let tr = (t & 0xFF) as i32;
        let tg = ((t >> 8) & 0xFF) as i32;
        let tb = ((t >> 16) & 0xFF) as i32;
        let ta = (t >> 24) as i32;
        match c.tex.tfx {
            0 => {
                r = ((tr * r) >> 7).min(255);
                g = ((tg * g) >> 7).min(255);
                b = ((tb * b) >> 7).min(255);
                if c.tex.tcc {
                    a = ((ta * a) >> 7).min(255);
                }
            }
            1 => {
                r = tr;
                g = tg;
                b = tb;
                if c.tex.tcc {
                    a = ta;
                }
            }
            2 => {
                r = (((tr * r) >> 7) + a).min(255);
                g = (((tg * g) >> 7) + a).min(255);
                b = (((tb * b) >> 7) + a).min(255);
                if c.tex.tcc {
                    a = (ta + a).min(255);
                }
            }
            _ => {
                r = (((tr * r) >> 7) + a).min(255);
                g = (((tg * g) >> 7) + a).min(255);
                b = (((tb * b) >> 7) + a).min(255);
                if c.tex.tcc {
                    a = ta;
                }
            }
        }
    }
    if c.fge {
        let f = fog;
        r = (f * r + (255 - f) * c.fogcol[0]) >> 8;
        g = (f * g + (255 - f) * c.fogcol[1]) >> 8;
        b = (f * b + (255 - f) * c.fogcol[2]) >> 8;
    }

    let mut fb_on = true;
    let mut z_on = c.zwrite;
    let mut fbmsk = c.fbmsk;
    if c.ate && !atest(c.atst, a, c.aref) {
        match c.afail {
            0 => return,
            1 => z_on = false,
            2 => fb_on = false,
            _ => {
                z_on = false;
                fbmsk |= 0xFF00_0000;
            }
        }
    }

    let fa = c.fb_swz.addr(c.fbp, c.fbw, x as u32, y as u32);
    let mut dst = 0u32;
    let mut have = false;
    if c.date && c.fmt != FMT24 {
        dst = rd_fb(c.fmt, vram, fa);
        have = true;
        let bit = if c.fmt == FMT16 { dst & 0x8000 != 0 } else { dst >> 31 != 0 };
        if bit != c.datm {
            return;
        }
    }

    if c.zte {
        if c.ztst == 0 {
            return;
        }
        if c.ztst >= 2 || z_on {
            let za = c.z_swz.addr(c.zbp, c.fbw, x as u32, y as u32);
            if c.ztst >= 2 {
                let zd = match c.zfmt {
                    FMT16 => rd16(vram, za),
                    FMT24 => vram[za as usize] & 0xFF_FFFF,
                    _ => vram[za as usize],
                };
                let pass = if c.ztst == 2 { z >= zd } else { z > zd };
                if !pass {
                    return;
                }
            }
            if z_on {
                match c.zfmt {
                    FMT16 => wr16(vram, za, z),
                    FMT24 => {
                        let i = za as usize;
                        vram[i] = (vram[i] & 0xFF00_0000) | (z & 0xFF_FFFF);
                    }
                    _ => vram[za as usize] = z,
                }
            }
        }
    }
    if !fb_on {
        return;
    }

    if c.abe && (!c.pabe || a >= 0x80) {
        if !have {
            dst = rd_fb(c.fmt, vram, fa);
            have = true;
        }
        let (dr, dg, db, da) = match c.fmt {
            FMT16 => (
                ((dst & 0x1F) << 3) as i32,
                (((dst >> 5) & 0x1F) << 3) as i32,
                (((dst >> 10) & 0x1F) << 3) as i32,
                if dst & 0x8000 != 0 { 0x80 } else { 0 },
            ),
            FMT24 => (
                (dst & 0xFF) as i32,
                ((dst >> 8) & 0xFF) as i32,
                ((dst >> 16) & 0xFF) as i32,
                0x80,
            ),
            _ => (
                (dst & 0xFF) as i32,
                ((dst >> 8) & 0xFF) as i32,
                ((dst >> 16) & 0xFF) as i32,
                (dst >> 24) as i32,
            ),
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
        let d = c.dimx[(y & 3) as usize][(x & 3) as usize];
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

    if c.fmt == FMT16 {
        let c16 = ((r as u32) >> 3)
            | (((g as u32) >> 3) << 5)
            | (((b as u32) >> 3) << 10)
            | ((ao >> 7) << 15);
        let m = mask16(fbmsk);
        let out = if m == 0 {
            c16
        } else {
            let old = if have { dst } else { rd16(vram, fa) };
            (c16 & !m) | (old & m)
        };
        wr16(vram, fa, out);
    } else {
        let c32 = (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (ao << 24);
        let m = if c.fmt == FMT24 { fbmsk | 0xFF00_0000 } else { fbmsk };
        let i = fa as usize;
        vram[i] = if m == 0 {
            c32
        } else {
            let old = if have { dst } else { vram[i] };
            (c32 & !m) | (old & m)
        };
    }
}

/// `bilinear` without branches: always reads all four taps (a tap with weight 0 adds 0, so the
/// result is identical). Better when the fractions vary from pixel to pixel.
#[inline(always)]
pub(super) fn bilinear4(fu: u32, fv: u32, c00: u32, c10: u32, c01: u32, c11: u32) -> u32 {
    const M: u32 = 0x00FF_00FF;
    let w00 = (16 - fu) * (16 - fv);
    let w10 = fu * (16 - fv);
    let w01 = (16 - fu) * fv;
    let w11 = fu * fv;
    let rb = (c00 & M) * w00 + (c10 & M) * w10 + (c01 & M) * w01 + (c11 & M) * w11;
    let ga = ((c00 >> 8) & M) * w00 + ((c10 >> 8) & M) * w10 + ((c01 >> 8) & M) * w01 + ((c11 >> 8) & M) * w11;
    ((rb >> 8) & M) | (ga & !M)
}
