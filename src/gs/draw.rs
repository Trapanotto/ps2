//! Vertex queue, drawing kick and rasterization of points, lines, triangles and sprites.
//!
//! Coordinates are 12.4 fixed point. Pixels are sampled at integer window coordinates with a
//! top-left fill rule. Attributes are interpolated with plane equations evaluated once per span
//! and stepped incrementally per pixel.

use super::pixel::*;
use super::prof::*;
use super::texcache::{block_span, texel_bounds};
use super::vram::*;
use super::Gs;

#[derive(Clone, Copy, Default)]
pub(super) struct Vertex {
    pub x: i32,
    pub y: i32,
    pub z: u32,
    pub f: u8,
    pub rgba: [u8; 4],
    pub q: f32,
    pub s: f32,
    pub t: f32,
    pub u: i32,
    pub v: i32,
}

#[inline(always)]
fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}
#[inline(always)]
fn ceil_div(a: i64, b: i64) -> i64 {
    -((-a).div_euclid(b))
}
/// `v.floor() as i32` without the libm call (x86-64 baseline has no SSE4.1 `roundsd`).
/// Bit-identical for every input, including NaN (0) and out-of-range values (saturated).
#[inline(always)]
pub(super) fn ffloor(v: f64) -> i32 {
    let i = v as i32;
    if (i as f64) > v {
        i.saturating_sub(1)
    } else {
        i
    }
}

#[inline(always)]
fn cl8(v: f64) -> i32 {
    (v as i32).clamp(0, 255)
}
#[inline(always)]
fn sext(v: u64, bits: u32) -> i32 {
    ((v << (64 - bits)) as i64 >> (64 - bits)) as i32
}

/// Interpolated attributes: r, g, b, a, fog, s|u, t|v, q.
type Attrs = [f64; 8];

#[inline(always)]
fn attrs(v: &Vertex, fst: bool) -> Attrs {
    [
        v.rgba[0] as f64,
        v.rgba[1] as f64,
        v.rgba[2] as f64,
        v.rgba[3] as f64,
        v.f as f64,
        if fst { v.u as f64 } else { v.s as f64 },
        if fst { v.v as f64 } else { v.t as f64 },
        v.q as f64,
    ]
}

/// Evaluate interpolated attributes at a pixel and run the pixel pipeline.
#[inline(always)]
fn shade(c: &DrawCtx, pal: &[u32; 256], vram: &mut [u32], x: i32, y: i32, at: &Attrs, z: f64) {
    let col = [cl8(at[0]), cl8(at[1]), cl8(at[2]), cl8(at[3])];
    let fog = cl8(at[4]);
    let (u, v) = if !c.tme {
        (0, 0)
    } else if c.fst {
        (ffloor(at[5]), ffloor(at[6]))
    } else {
        let iq = 1.0 / at[7];
        (ffloor(at[5] * iq * c.tw16), ffloor(at[6] * iq * c.th16))
    };
    let zi = (z as u32).min(c.zmax);
    plot(c, pal, vram, x, y, zi, col, fog, u, v);
}

impl Gs {
    /// XYZ(F)2/3 write: append a vertex and draw when the primitive is complete (if `kick`).
    pub(super) fn vertex_kick(&mut self, x: u32, y: u32, z: u32, f: Option<u8>, kick: bool) {
        if let Some(f) = f {
            self.fog = f;
        }
        let vtx = Vertex {
            x: x as i32,
            y: y as i32,
            z,
            f: self.fog,
            rgba: self.rgba,
            q: self.q,
            s: self.s,
            t: self.t,
            u: self.u as i32,
            v: self.v as i32,
        };
        let prim = (self.prim & 7) as u32;
        let need = match prim {
            0 => 1,
            1 | 2 | 6 => 2,
            3..=5 => 3,
            _ => return,
        };
        if self.vcount >= 3 {
            self.vcount = 0;
        }
        self.vq[self.vcount] = vtx;
        self.vcount += 1;
        if self.vcount < need {
            return;
        }
        if kick {
            self.stats[super::STAT_PRIMS] += 1;
            let vq = self.vq;
            let t = self.prof.start();
            let px0 = self.prof.pixels;
            if self.prof.trace {
                let attr = if self.prmodecont & 1 != 0 { self.prim } else { self.prmode };
                let cx = self.ctx[((attr >> 9) & 1) as usize];
                let n = match prim {
                    0 => 1,
                    3..=5 => 3,
                    _ => 2,
                };
                print!(
                    "prim {prim} attr {attr:03x} frame {:x} zbuf {:x} tex0 {:x} tex1 {:x} clamp {:x} test {:x} alpha {:x} xyoff {:x} |",
                    cx.frame, cx.zbuf, cx.tex0, cx.tex1, cx.clamp, cx.test, cx.alpha, cx.xyoffset
                );
                for v in &vq[..n] {
                    print!(" ({:.2},{:.2} z{:x} uv {},{} stq {},{},{} c{:?})", v.x as f32 / 16.0, v.y as f32 / 16.0, v.z, v.u as f32 / 16.0, v.v as f32 / 16.0, v.s, v.t, v.q, v.rgba);
                }
                println!();
            }
            let k = match prim {
                0 => {
                    self.draw_point(vq[0]);
                    P_POINT
                }
                1 | 2 => {
                    self.draw_line(vq[0], vq[1]);
                    P_LINE
                }
                3..=5 => {
                    self.draw_triangle(vq);
                    P_TRI
                }
                _ => {
                    self.draw_sprite(vq[0], vq[1]);
                    P_SPRITE
                }
            };
            if self.prof.enabled && (k == P_TRI || k == P_SPRITE) {
                let ns0 = self.prof.ns[k];
                self.prof.stop(k, t);
                let e = &mut self.prof.feat[(k == P_SPRITE) as usize][self.prof.last_key];
                e.0 += 1;
                e.1 += self.prof.pixels[k] - px0[k];
                e.2 += self.prof.ns[k] - ns0;
            } else {
                self.prof.stop(k, t);
            }
        }
        match prim {
            2 => {
                self.vq[0] = self.vq[1];
                self.vcount = 1;
            }
            4 => {
                self.vq[0] = self.vq[1];
                self.vq[1] = self.vq[2];
                self.vcount = 2;
            }
            5 => {
                self.vq[1] = self.vq[2];
                self.vcount = 2;
            }
            _ => self.vcount = 0,
        }
    }

    /// Decode the current drawing state into a `DrawCtx`. `q` is used for the LOD decision.
    pub(super) fn setup_draw(&mut self, q: f32) -> DrawCtx {
        let t = self.prof.start();
        let c = self.setup_draw_inner(q);
        self.texcache.mark_draw(&c);
        self.prof.stop(P_SETUP, t);
        if self.prof.enabled {
            self.prof.last_key = (c.tme as usize)
                | ((c.tme && c.tex.linear) as usize) << 1
                | (c.abe as usize) << 2
                | ((c.zte && c.ztst >= 2) as usize) << 3
                | (c.ate as usize) << 4
                | (c.fge as usize) << 5
                | ((c.fmt == FMT16) as usize) << 6
                | (c.date as usize) << 7
                | (c.zwrite as usize) << 8;
        }
        c
    }

    fn setup_draw_inner(&mut self, q: f32) -> DrawCtx {
        let attr = if self.prmodecont & 1 != 0 { self.prim } else { self.prmode };
        let iip = attr & (1 << 3) != 0;
        let tme = attr & (1 << 4) != 0;
        let fge = attr & (1 << 5) != 0;
        let abe = attr & (1 << 6) != 0;
        let fst = attr & (1 << 8) != 0;
        let cx = self.ctx[((attr >> 9) & 1) as usize];

        let frame = cx.frame;
        let fpsm = ((frame >> 24) & 0x3F) as u32;
        let fmt = match fpsm {
            PSMCT24 | PSMZ24 => FMT24,
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => FMT16,
            _ => FMT32,
        };
        let zbuf = cx.zbuf;
        let zpsm = 0x30 | ((zbuf >> 24) & 0xF) as u32;
        let (zfmt, zmax) = match zpsm {
            PSMZ24 => (FMT24, 0xFF_FFFF),
            PSMZ16 | PSMZ16S => (FMT16, 0xFFFF),
            _ => (FMT32, u32::MAX),
        };
        let test = cx.test;
        let zte = (test >> 16) & 1 != 0;
        let al = cx.alpha;
        let sc = cx.scissor;
        let xo = cx.xyoffset;
        let mut dimx = [[0i32; 4]; 4];
        for (yy, row) in dimx.iter_mut().enumerate() {
            for (xx, d) in row.iter_mut().enumerate() {
                *d = sext(self.dimx >> (yy * 16 + xx * 4), 3);
            }
        }

        let tex0 = cx.tex0;
        let tpsm = ((tex0 >> 20) & 0x3F) as u32;
        let kind = match tpsm {
            PSMCT24 | PSMZ24 => TexKind::C24,
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => TexKind::C16,
            PSMT8 => TexKind::I8,
            PSMT4 => TexKind::I4,
            PSMT8H => TexKind::I8H,
            PSMT4HL => TexKind::I4HL,
            PSMT4HH => TexKind::I4HH,
            _ => TexKind::C32,
        };
        if tme && is_indexed(tpsm) {
            self.refresh_pal(tex0);
        }
        let tw = ((tex0 >> 26) & 0xF).min(10) as u32;
        let th = ((tex0 >> 30) & 0xF).min(10) as u32;
        let cl = cx.clamp;
        let t1 = cx.tex1;
        let lod = if t1 & 1 != 0 {
            sext(t1 >> 32, 12) as f32 / 16.0
        } else {
            (1.0 / q.abs()).log2() * (1u32 << ((t1 >> 19) & 3)) as f32
                + sext(t1 >> 32, 12) as f32 / 16.0
        };
        let linear = if lod > 0.0 {
            matches!((t1 >> 6) & 7, 1 | 4 | 5)
        } else {
            (t1 >> 5) & 1 != 0
        };
        let tex = TexCtx {
            tex0,
            tws: tw,
            swz: swizzle(tpsm),
            tbp: (tex0 & 0x3FFF) as u32,
            tbw: ((tex0 >> 14) & 0x3F) as u32,
            kind,
            w: 1 << tw,
            h: 1 << th,
            wms: (cl & 3) as u32,
            wmt: ((cl >> 2) & 3) as u32,
            minu: ((cl >> 4) & 0x3FF) as i32,
            maxu: ((cl >> 14) & 0x3FF) as i32,
            minv: ((cl >> 24) & 0x3FF) as i32,
            maxv: ((cl >> 34) & 0x3FF) as i32,
            tcc: (tex0 >> 34) & 1 != 0,
            tfx: ((tex0 >> 35) & 3) as u32,
            ta0: (self.texa & 0xFF) as u32,
            ta1: ((self.texa >> 32) & 0xFF) as u32,
            aem: (self.texa >> 15) & 1 != 0,
            linear,
        };

        DrawCtx {
            fb_swz: swizzle(fpsm),
            fbp: ((frame & 0x1FF) as u32) << 5,
            fbw: ((frame >> 16) & 0x3F) as u32,
            fmt,
            fbmsk: (frame >> 32) as u32,
            z_swz: swizzle(zpsm),
            zbp: ((zbuf & 0x1FF) as u32) << 5,
            zfmt,
            zmax,
            zte,
            ztst: ((test >> 17) & 3) as u32,
            zwrite: zte && (zbuf >> 32) & 1 == 0,
            ate: test & 1 != 0,
            atst: ((test >> 1) & 7) as u32,
            aref: ((test >> 4) & 0xFF) as i32,
            afail: ((test >> 12) & 3) as u32,
            date: (test >> 14) & 1 != 0,
            datm: (test >> 15) & 1 != 0,
            abe,
            ba: (al & 3) as u32,
            bb: ((al >> 2) & 3) as u32,
            bc: ((al >> 4) & 3) as u32,
            bd: ((al >> 6) & 3) as u32,
            fix: ((al >> 32) & 0xFF) as i32,
            pabe: self.pabe & 1 != 0,
            fba: ((cx.fba & 1) as u32) << 7,
            colclamp: self.colclamp & 1 != 0,
            dither: self.dthe & 1 != 0 && fmt == FMT16,
            dimx,
            fge,
            fogcol: [
                (self.fogcol & 0xFF) as i32,
                ((self.fogcol >> 8) & 0xFF) as i32,
                ((self.fogcol >> 16) & 0xFF) as i32,
            ],
            tme,
            fst,
            iip,
            tex,
            tw16: (16u32 << tw) as f64,
            th16: (16u32 << th) as f64,
            sc: [
                (sc & 0x7FF) as i32,
                ((sc >> 32) & 0x7FF) as i32,
                ((sc >> 16) & 0x7FF) as i32,
                ((sc >> 48) & 0x7FF) as i32,
            ],
            ofx: (xo & 0xFFFF) as i32,
            ofy: ((xo >> 32) & 0xFFFF) as i32,
            scanmsk: (self.scanmsk & 3) as u32,
        }
    }

    fn draw_point(&mut self, v: Vertex) {
        let c = self.setup_draw(v.q);
        let x = (v.x - c.ofx + 8) >> 4;
        let y = (v.y - c.ofy + 8) >> 4;
        if x < c.sc[0] || x > c.sc[2] || y < c.sc[1] || y > c.sc[3] || !c.row_ok(y) {
            return;
        }
        self.prof.pixels[P_POINT] += 1;
        let at = attrs(&v, c.fst);
        shade(&c, &self.pal, &mut self.vram, x, y, &at, v.z as f64);
    }

    fn draw_line(&mut self, a: Vertex, b: Vertex) {
        let c = self.setup_draw(b.q);
        let ax = (a.x - c.ofx + 8) >> 4;
        let ay = (a.y - c.ofy + 8) >> 4;
        let bx = (b.x - c.ofx + 8) >> 4;
        let by = (b.y - c.ofy + 8) >> 4;
        let dx = bx - ax;
        let dy = by - ay;
        let n = dx.abs().max(dy.abs());
        if n == 0 {
            return;
        }
        let mut a0 = attrs(&a, c.fst);
        let a1 = attrs(&b, c.fst);
        if !c.iip {
            a0[..4].copy_from_slice(&a1[..4]);
        }
        self.prof.pixels[P_LINE] += n as u64;
        let inv = 1.0 / n as f64;
        let (za, zb) = (a.z as f64, b.z as f64);
        let pal = &self.pal;
        let vram = &mut self.vram[..];
        let mut at = [0f64; 8];
        // The last pixel of a line is not drawn.
        for i in 0..n {
            let t = i as f64 * inv;
            let x = ax + (dx as f64 * t).round() as i32;
            let y = ay + (dy as f64 * t).round() as i32;
            if x < c.sc[0] || x > c.sc[2] || y < c.sc[1] || y > c.sc[3] || !c.row_ok(y) {
                continue;
            }
            for k in 0..8 {
                at[k] = a0[k] + (a1[k] - a0[k]) * t;
            }
            shade(&c, pal, vram, x, y, &at, za + (zb - za) * t);
        }
    }

    fn draw_triangle(&mut self, vs: [Vertex; 3]) {
        let c = self.setup_draw(vs[2].q);
        let mut p = [(0i64, 0i64); 3];
        for i in 0..3 {
            p[i] = ((vs[i].x - c.ofx) as i64, (vs[i].y - c.ofy) as i64);
        }
        let mut area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[2].0 - p[0].0) * (p[1].1 - p[0].1);
        if area == 0 {
            return;
        }
        let mut vv = vs;
        if area < 0 {
            p.swap(1, 2);
            vv.swap(1, 2);
            area = -area;
        }
        let mut at = [[0f64; 8]; 3];
        let mut zz = [0f64; 3];
        for i in 0..3 {
            at[i] = attrs(&vv[i], c.fst);
            zz[i] = vv[i].z as f64;
            if !c.iip {
                for k in 0..4 {
                    at[i][k] = vs[2].rgba[k] as f64;
                }
            }
        }
        let e1x = (p[1].0 - p[0].0) as f64;
        let e1y = (p[1].1 - p[0].1) as f64;
        let e2x = (p[2].0 - p[0].0) as f64;
        let e2y = (p[2].1 - p[0].1) as f64;
        let inv = 1.0 / area as f64;
        // Gradients per 1/16 pixel.
        let mut gx = [0f64; 8];
        let mut gy = [0f64; 8];
        let mut sx = [0f64; 8];
        for k in 0..8 {
            let d1 = at[1][k] - at[0][k];
            let d2 = at[2][k] - at[0][k];
            gx[k] = (d1 * e2y - d2 * e1y) * inv;
            gy[k] = (d2 * e1x - d1 * e2x) * inv;
            sx[k] = gx[k] * 16.0;
        }
        let (zgx, zgy) = {
            let d1 = zz[1] - zz[0];
            let d2 = zz[2] - zz[0];
            ((d1 * e2y - d2 * e1y) * inv, (d2 * e1x - d1 * e2x) * inv)
        };
        let zsx = zgx * 16.0;

        let miny = p[0].1.min(p[1].1).min(p[2].1);
        let maxy = p[0].1.max(p[1].1).max(p[2].1);
        let ys = ceil_div(miny, 16).max(c.sc[1] as i64);
        let ye = floor_div(maxy, 16).min(c.sc[3] as i64);
        if ys > ye {
            return;
        }
        // Edges a->b: (xa, ya, dx, dy, bias). Inside: dx*(Py-ya) - dy*(Px-xa) - bias >= 0.
        let mut edges = [(0i64, 0i64, 0i64, 0i64, 0i64); 3];
        for (i, &(ia, ib)) in [(0usize, 1usize), (1, 2), (2, 0)].iter().enumerate() {
            let dx = p[ib].0 - p[ia].0;
            let dy = p[ib].1 - p[ia].1;
            let top_left = dy < 0 || (dy == 0 && dx > 0);
            edges[i] = (p[ia].0, p[ia].1, dx, dy, if top_left { 0 } else { 1 });
        }
        let (x0, y0) = (p[0].0 as f64, p[0].1 as f64);
        let pal = &self.pal;
        let vram = &mut self.vram[..];
        if let Some(f) = c.fast_flags().filter(|_| !self.generic_only) {
            let s = TriSetup { at0: at[0], gx, gy, sx, z0: zz[0], zgx, zgy, zsx, x0, y0, ys, ye, edges };
            let mut c = c;
            let mut lin: &[u32] = &[];
            if c.tme {
                if let Some(i) = self.cached_texture(&c) {
                    c.tex.kind = TexKind::Lin;
                    lin = &self.texcache.entries[i].data;
                }
            }
            let f = if c.tex.kind == TexKind::Lin { f & !F_T32 } else { f };
            let pal = &self.pal;
            let vram = &mut self.vram[..];
            let n = dispatch_flags!(f, tri_fast(&c, pal, lin, vram, &s));
            self.prof.pixels[P_TRI] += n;
            return;
        }
        let mut vals = [0f64; 8];
        for py in ys..=ye {
            if !c.row_ok(py as i32) {
                continue;
            }
            let py16 = py * 16;
            let mut lo = c.sc[0] as i64;
            let mut hi = c.sc[2] as i64;
            for &(xa, ya, dx, dy, bias) in &edges {
                let cc = dx * (py16 - ya) + dy * xa - bias;
                if dy == 0 {
                    if cc < 0 {
                        hi = lo - 1;
                        break;
                    }
                } else if dy > 0 {
                    hi = hi.min(floor_div(cc, 16 * dy));
                } else {
                    lo = lo.max(ceil_div(-cc, -16 * dy));
                }
            }
            if lo > hi {
                continue;
            }
            self.prof.pixels[P_TRI] += (hi - lo + 1) as u64;
            let fx = (lo * 16) as f64 - x0;
            let fy = py16 as f64 - y0;
            for k in 0..8 {
                vals[k] = at[0][k] + gx[k] * fx + gy[k] * fy;
            }
            let mut z = zz[0] + zgx * fx + zgy * fy;
            for px in lo..=hi {
                shade(&c, pal, vram, px as i32, py as i32, &vals, z);
                for k in 0..8 {
                    vals[k] += sx[k];
                }
                z += zsx;
            }
        }
    }

    fn draw_sprite(&mut self, a: Vertex, b: Vertex) {
        let c = self.setup_draw(b.q);
        let mut x0 = (a.x - c.ofx) as i64;
        let mut x1 = (b.x - c.ofx) as i64;
        let mut y0 = (a.y - c.ofy) as i64;
        let mut y1 = (b.y - c.ofy) as i64;
        let (mut u0, mut u1, mut v0, mut v1) = if c.fst {
            (a.u as f64, b.u as f64, a.v as f64, b.v as f64)
        } else {
            let iq = 1.0 / b.q as f64;
            (
                a.s as f64 * iq * c.tw16,
                b.s as f64 * iq * c.tw16,
                a.t as f64 * iq * c.th16,
                b.t as f64 * iq * c.th16,
            )
        };
        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut u0, &mut u1);
        }
        if y0 > y1 {
            std::mem::swap(&mut y0, &mut y1);
            std::mem::swap(&mut v0, &mut v1);
        }
        if x0 == x1 || y0 == y1 {
            return;
        }
        let px0 = ceil_div(x0, 16).max(c.sc[0] as i64);
        let px1 = (ceil_div(x1, 16) - 1).min(c.sc[2] as i64);
        let py0 = ceil_div(y0, 16).max(c.sc[1] as i64);
        let py1 = (ceil_div(y1, 16) - 1).min(c.sc[3] as i64);
        if px0 > px1 || py0 > py1 {
            return;
        }
        let dudx = (u1 - u0) / (x1 - x0) as f64;
        let dvdy = (v1 - v0) / (y1 - y0) as f64;
        let us = u0 + dudx * (px0 * 16 - x0) as f64;
        let du = dudx * 16.0;
        let col = [b.rgba[0] as i32, b.rgba[1] as i32, b.rgba[2] as i32, b.rgba[3] as i32];
        let fog = b.f as i32;
        let z = b.z.min(c.zmax);
        self.prof.pixels[P_SPRITE] += ((px1 - px0 + 1) * (py1 - py0 + 1)) as u64;
        let pal = &self.pal;
        let vram = &mut self.vram[..];
        if let Some(f) = c.fast_flags().filter(|_| !self.generic_only) {
            let s = SpriteSpan {
                px0: px0 as i32,
                px1: px1 as i32,
                py0: py0 as i32,
                py1: py1 as i32,
                y0,
                v0,
                dvdy,
                us,
                du,
                col,
                z,
                fixed: false,
                ufix: (0, 0),
            };
            let mut s = s;
            if let Some(fx) = exact_fixed(us, du, px1 - px0 + 1) {
                s.fixed = true;
                s.ufix = fx;
            }
            dispatch_flags!(f, sprite_fast(&c, pal, vram, &s));
            return;
        }
        for py in py0..=py1 {
            if !c.row_ok(py as i32) {
                continue;
            }
            let vv = ffloor(v0 + dvdy * (py * 16 - y0) as f64);
            let mut u = us;
            for px in px0..=px1 {
                plot(&c, pal, vram, px as i32, py as i32, z, col, fog, ffloor(u), vv);
                u += du;
            }
        }
    }
}

/// Sprite parameters for `sprite_fast` (computed exactly as in `draw_sprite`).
pub(super) struct SpriteSpan {
    px0: i32,
    px1: i32,
    py0: i32,
    py1: i32,
    y0: i64,
    v0: f64,
    dvdy: f64,
    us: f64,
    du: f64,
    col: [i32; 4],
    z: u32,
    /// The u sequence `us + k * du` is exactly representable in 16.16 fixed point (see
    /// `exact_fixed`): step `ufix` = (start, step) instead of f64 + floor.
    fixed: bool,
    ufix: (i64, i64),
}

/// If `start + k * step` (k < n) is exactly a 16.16 fixed-point value with magnitude < 2^30
/// for every k, return (start, step) in 16.16. f64 then computes every partial sum without
/// rounding (dyadic values needing < 47 significant bits), so stepping the f64 sum and flooring
/// gives the same integers as the fixed-point sequence.
fn exact_fixed(start: f64, step: f64, n: i64) -> Option<(i64, i64)> {
    let a = start * 65536.0;
    let b = step * 65536.0;
    let lim = (1i64 << 46) as f64;
    if !(a.abs() < lim && b.abs() < lim) || a != a.trunc() || b != b.trunc() {
        return None;
    }
    let (a, b) = (a as i64, b as i64);
    let end = a.checked_add(b.checked_mul(n)?)?;
    if a.abs() >= 1 << 46 || end.abs() >= 1 << 46 {
        return None;
    }
    Some((a, b))
}

/// The sprite's texture lies in memory the sprite does not write (so texels decoded ahead of
/// drawing are still current when used).
fn texture_disjoint(c: &DrawCtx, s: &SpriteSpan, zuse: bool) -> bool {
    let t = &c.tex;
    let (xmax, ymax) = texel_bounds(t);
    let Some(tex) = block_span(t.swz, t.tbp, t.tbw, xmax, 0, ymax) else { return false };
    let overlaps = |r: Option<(u32, u32)>| r.map_or(true, |(a, b)| a < tex.1 && tex.0 < b);
    if overlaps(block_span(c.fb_swz, c.fbp, c.fbw, s.px1 as u32, s.py0 as u32, s.py1 as u32)) {
        return false;
    }
    !(zuse && overlaps(block_span(c.z_swz, c.zbp, c.fbw, s.px1 as u32, s.py0 as u32, s.py1 as u32)))
}

/// Textured sprite whose rows sample fewer texels than they have pixels (magnification): the
/// texel rows a span needs are decoded once into linear buffers (shared between consecutive
/// pixel rows that use the same texel rows), then filtered from there. Same wrap, texel decode
/// and filter arithmetic as `sample_row`, so the result is identical.
fn sprite_cached<const F: u32>(c: &DrawCtx, pal: &[u32; 256], vram: &mut Vram, s: &SpriteSpan, ui: &[i32], kmin: i32, nk: usize) {
    let lin = F & F_LIN != 0;
    let t = &c.tex;
    let zuse = F & (F_ZTEST | F_ZWRITE) != 0;
    let mut ys = [i32::MIN; 2];
    let mut bufs = [vec![0u32; nk], vec![0u32; nk]];
    for py in s.py0..=s.py1 {
        if !c.row_ok(py) {
            continue;
        }
        let vv = ffloor(s.v0 + s.dvdy * (py as i64 * 16 - s.y0) as f64);
        let (ty0, ty1, fv) = if lin {
            let v = vv - 8;
            (
                wrap(v >> 4, t.wmt, t.h, t.minv, t.maxv),
                wrap((v >> 4) + 1, t.wmt, t.h, t.minv, t.maxv),
                (v & 15) as u32,
            )
        } else {
            let y = wrap(vv >> 4, t.wmt, t.h, t.minv, t.maxv);
            (y, y, 0)
        };
        // Make sure the needed texel rows are decoded (slot of ty0 first, then ty1).
        let mut slot = [0usize; 2];
        for (j, &y) in [ty0, ty1].iter().enumerate() {
            if j == 1 && fv == 0 {
                slot[1] = slot[0];
                break;
            }
            if let Some(k) = ys.iter().position(|&v| v == y) {
                slot[j] = k;
                continue;
            }
            // Evict a slot that does not hold the other needed row.
            let k = if j == 1 { 1 - slot[0] } else if ys[0] == ty1 && fv != 0 { 1 } else { 0 };
            let r = t.swz.row(t.tbp, t.tbw, y as u32);
            for (i, b) in bufs[k].iter_mut().enumerate() {
                let x = wrap(kmin + i as i32, t.wms, t.w, t.minu, t.maxu) as u32;
                *b = if F & F_T32 != 0 {
                    row_texel::<true>(t, pal, vram, &r, x)
                } else {
                    row_texel::<false>(t, pal, vram, &r, x)
                };
            }
            ys[k] = y;
            slot[j] = k;
        }
        let (b0, b1) = (&bufs[slot[0]], &bufs[slot[1]]);
        let fr = c.fb_swz.row(c.fbp, c.fbw, py as u32);
        let zr = c.z_swz.row(c.zbp, c.fbw, py as u32);
        for (i, px) in (s.px0..=s.px1).enumerate() {
            let fa = fr.at32(px as u32);
            let za = if zuse { zr.at32(px as u32) } else { 0 };
            if F & F_ZTEST != 0 && !ztest_fast(c, vram, za, s.z) {
                continue;
            }
            let texel = if lin {
                let u = ui[i] - 8;
                let k = ((u >> 4) - kmin) as usize;
                bilinear((u & 15) as u32, fv, |dx, dy| (if dy { b1 } else { b0 })[k + dx as usize])
            } else {
                b0[((ui[i] >> 4) - kmin) as usize]
            };
            plot_fast::<F>(c, vram, fa, za, s.z, s.col, texel);
        }
    }
}

/// Integer u (1/16 texel) of every pixel of a sprite row (the same for all rows).
fn sprite_us(s: &SpriteSpan, n: usize) -> Vec<i32> {
    let mut ui = Vec::with_capacity(n);
    let (mut u, mut ufix) = (s.us, s.ufix.0);
    for _ in 0..n {
        ui.push(if s.fixed { (ufix >> 16) as i32 } else { ffloor(u) });
        ufix += s.ufix.1;
        u += s.du;
    }
    ui
}

/// C32 / C24 texel at word address `a`.
#[inline(always)]
fn texel32(t: &TexCtx, vram: &Vram, a: u32) -> u32 {
    let c = vram[a as usize & (VRAM_WORDS - 1)];
    if t.kind == TexKind::C24 {
        let c = c & 0xFF_FFFF;
        let al = if t.aem && c == 0 { 0 } else { t.ta0 };
        c | (al << 24)
    } else {
        c
    }
}

/// Sprite with separable 32-bit frame / Z / texture layouts (`SepAddr`): every per-column part
/// of the frame, Z and texel addresses (and the texel x coordinates and filter fractions) is
/// computed once per sprite, every per-row part once per row. Texels are still read from VRAM
/// at the pixel, so the result equals `sample_row` + `plot_fast` exactly.
fn sprite_sep<const F: u32>(c: &DrawCtx, vram: &mut Vram, s: &SpriteSpan) {
    let tme = F & F_TME != 0;
    let lin = F & F_LIN != 0;
    let zuse = F & (F_ZTEST | F_ZWRITE) != 0;
    let n = (s.px1 - s.px0 + 1) as usize;
    let fbs = c.fb_swz.sep().unwrap();
    let xf: Vec<u32> = (s.px0..=s.px1).map(|x| fbs.x_part(x as u32)).collect();
    let zs = c.z_swz.sep();
    let xz: Vec<u32> = if zuse { (s.px0..=s.px1).map(|x| zs.unwrap().x_part(x as u32)).collect() } else { Vec::new() };
    let t = &c.tex;
    let ts = if tme { t.swz.sep() } else { None };
    let (mut xt0, mut xt1, mut fus) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(ts) = ts {
        for u in sprite_us(s, n) {
            let u = if lin { u - 8 } else { u };
            let k = u >> 4;
            xt0.push(ts.x_part(wrap(k, t.wms, t.w, t.minu, t.maxu) as u32));
            if lin {
                xt1.push(ts.x_part(wrap(k + 1, t.wms, t.w, t.minu, t.maxu) as u32));
                fus.push((u & 15) as u8);
            }
        }
    }
    // MODULATE with a vertex colour of 1.0 (0x80) is DECAL: (t * 128) >> 7 == t.

    let m = VRAM_WORDS as u32 - 1;
    for py in s.py0..=s.py1 {
        if !c.row_ok(py) {
            continue;
        }
        let bf = fbs.y_part(c.fbp, c.fbw, py as u32);
        let bz = if zuse { zs.unwrap().y_part(c.zbp, c.fbw, py as u32) } else { 0 };
        let (mut bt0, mut bt1, mut fv) = (0, 0, 0);
        if let Some(ts) = ts {
            let vv = ffloor(s.v0 + s.dvdy * (py as i64 * 16 - s.y0) as f64);
            let v = if lin { vv - 8 } else { vv };
            bt0 = ts.y_part(t.tbp, t.tbw, wrap(v >> 4, t.wmt, t.h, t.minv, t.maxv) as u32);
            if lin {
                bt1 = ts.y_part(t.tbp, t.tbw, wrap((v >> 4) + 1, t.wmt, t.h, t.minv, t.maxv) as u32);
                fv = (v & 15) as u32;
            }
        }
        for i in 0..n {
            let fa = bf.wrapping_add(xf[i]) & m;
            let za = if zuse { bz.wrapping_add(xz[i]) & m } else { 0 };
            if F & F_ZTEST != 0 && !ztest_fast(c, vram, za, s.z) {
                continue;
            }
            let tx = if !tme {
                0
            } else if lin {
                let (x0, x1) = (xt0[i], xt1[i]);
                bilinear(fus[i] as u32, fv, |dx, dy| {
                    texel32(t, vram, (if dy { bt1 } else { bt0 }).wrapping_add(if dx { x1 } else { x0 }))
                })
            } else {
                texel32(t, vram, bt0.wrapping_add(xt0[i]))
            };
            plot_fast::<F>(c, vram, fa, za, s.z, s.col, tx);
        }
    }
}

fn sprite_fast<const F: u32>(c: &DrawCtx, pal: &[u32; 256], vram: &mut [u32], s: &SpriteSpan) {
    let vram: &mut Vram = vram.try_into().unwrap();
    let zuse = F & (F_ZTEST | F_ZWRITE) != 0;
    let n = (s.px1 - s.px0 + 1) as usize;
    let sep_ok = c.fb_swz.sep().is_some()
        && (!zuse || c.z_swz.sep().is_some())
        && (F & F_TME == 0 || (F & F_T32 != 0 && c.tex.swz.sep().is_some()));
    if sep_ok && n >= 8 {
        sprite_sep::<F>(c, vram, s);
        return;
    }
    if F & F_TME != 0 && n >= 16 && s.py1 > s.py0 {
        let ui = sprite_us(s, n);
        let (lo, hi) = ui.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let (kmin, kmax) = if F & F_LIN != 0 { (((lo - 8) >> 4), ((hi - 8) >> 4) + 1) } else { (lo >> 4, hi >> 4) };
        let nk = (kmax as i64 - kmin as i64 + 1) as usize;
        if nk <= n && texture_disjoint(c, s, zuse) {
            sprite_cached::<F>(c, pal, vram, s, &ui, kmin, nk);
            return;
        }
    }
    for py in s.py0..=s.py1 {
        if !c.row_ok(py) {
            continue;
        }
        let vv = if F & F_TME != 0 {
            ffloor(s.v0 + s.dvdy * (py as i64 * 16 - s.y0) as f64)
        } else {
            0
        };
        let fr = c.fb_swz.row(c.fbp, c.fbw, py as u32);
        let zr = c.z_swz.row(c.zbp, c.fbw, py as u32);
        let trow = c.tex.row(vv);
        let mut u = s.us;
        let mut ufix = s.ufix.0;
        for px in s.px0..=s.px1 {
            let fa = fr.at32(px as u32);
            let za = if zuse { zr.at32(px as u32) } else { 0 };
            let ui = if F & F_TME == 0 {
                0
            } else if s.fixed {
                (ufix >> 16) as i32
            } else {
                ffloor(u)
            };
            if F & F_TME != 0 {
                if s.fixed {
                    ufix += s.ufix.1;
                } else {
                    u += s.du;
                }
            }
            if F & F_ZTEST != 0 && !ztest_fast(c, vram, za, s.z) {
                continue;
            }
            let t = if F & F_TME == 0 {
                0
            } else {
                match (F & F_LIN != 0, F & F_T32 != 0) {
                    (true, true) => sample_row::<true, true>(&c.tex, pal, vram, &trow, ui),
                    (true, false) => sample_row::<true, false>(&c.tex, pal, vram, &trow, ui),
                    (false, true) => sample_row::<false, true>(&c.tex, pal, vram, &trow, ui),
                    (false, false) => sample_row::<false, false>(&c.tex, pal, vram, &trow, ui),
                }
            };
            plot_fast::<F>(c, vram, fa, za, s.z, s.col, t);
        }
    }
}

/// Triangle setup for `tri_fast` (computed exactly as in `draw_triangle`).
pub(super) struct TriSetup {
    at0: Attrs,
    gx: Attrs,
    gy: Attrs,
    sx: Attrs,
    z0: f64,
    zgx: f64,
    zgy: f64,
    zsx: f64,
    x0: f64,
    y0: f64,
    ys: i64,
    ye: i64,
    edges: [(i64, i64, i64, i64, i64); 3],
}

/// Covered pixel range [lo, hi] of row `py` (empty if lo > hi).
#[inline(always)]
fn tri_row_bounds(c: &DrawCtx, edges: &[(i64, i64, i64, i64, i64); 3], py: i64) -> (i64, i64) {
    let py16 = py * 16;
    let mut lo = c.sc[0] as i64;
    let mut hi = c.sc[2] as i64;
    for &(xa, ya, dx, dy, bias) in edges {
        let cc = dx * (py16 - ya) + dy * xa - bias;
        if dy == 0 {
            if cc < 0 {
                hi = lo - 1;
                break;
            }
        } else if dy > 0 {
            hi = hi.min(floor_div(cc, 16 * dy));
        } else {
            lo = lo.max(ceil_div(-cc, -16 * dy));
        }
    }
    (lo, hi)
}

/// Fill a triangle with `plot_fast::<F>`; returns the number of pixels covered.
///
/// Attribute stepping is the same f64 sequence as the generic loop: each attribute is stepped
/// independently, so skipping the ones `F` does not use leaves the others bit-identical.
fn tri_fast<const F: u32>(c: &DrawCtx, pal: &[u32; 256], lin: &[u32], vram: &mut [u32], s: &TriSetup) -> u64 {
    let vram: &mut Vram = vram.try_into().unwrap();
    let zuse = F & (F_ZTEST | F_ZWRITE) != 0;
    let tme = F & F_TME != 0;
    let mut n = 0u64;
    for py in s.ys..=s.ye {
        if !c.row_ok(py as i32) {
            continue;
        }
        let (lo, hi) = tri_row_bounds(c, &s.edges, py);
        if lo > hi {
            continue;
        }
        n += (hi - lo + 1) as u64;
        let fx = (lo * 16) as f64 - s.x0;
        let fy = (py * 16) as f64 - s.y0;
        let mut vals = [0f64; 8];
        for k in 0..8 {
            vals[k] = s.at0[k] + s.gx[k] * fx + s.gy[k] * fy;
        }
        let mut z = s.z0 + s.zgx * fx + s.zgy * fy;
        // Flat shading: the colour gradients are (signed) zeros, the values never change.
        let flat = [cl8(vals[0]), cl8(vals[1]), cl8(vals[2]), cl8(vals[3])];
        let fr = c.fb_swz.row(c.fbp, c.fbw, py as u32);
        let zr = c.z_swz.row(c.zbp, c.fbw, py as u32);
        for px in lo..=hi {
            // Values at this pixel; step to the next one right away (the pixel may be skipped).
            let cur = vals;
            let zi = (z as u32).min(c.zmax);
            if c.iip {
                for k in 0..4 {
                    vals[k] += s.sx[k];
                }
            }
            if tme {
                vals[5] += s.sx[5];
                vals[6] += s.sx[6];
                if !c.fst {
                    vals[7] += s.sx[7];
                }
            }
            z += s.zsx;
            let za = if zuse { zr.at32(px as u32) } else { 0 };
            if F & F_ZTEST != 0 && !ztest_fast(c, vram, za, zi) {
                continue;
            }
            let col = if c.iip { [cl8(cur[0]), cl8(cur[1]), cl8(cur[2]), cl8(cur[3])] } else { flat };
            let t = if !tme {
                0
            } else {
                let (u, v) = if c.fst {
                    (ffloor(cur[5]), ffloor(cur[6]))
                } else {
                    let iq = 1.0 / cur[7];
                    (ffloor(cur[5] * iq * c.tw16), ffloor(cur[6] * iq * c.th16))
                };
                sample(&c.tex, pal, vram, lin, u, v)
            };
            let fa = fr.at32(px as u32);
            plot_fast::<F>(c, vram, fa, za, zi, col, t);
        }
    }
    n
}