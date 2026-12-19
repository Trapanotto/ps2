//! Micro benchmark of single GS primitive types: `cargo run --release --example gsbench`.
//! Prints ns per pixel for a few full-screen sprite / triangle configurations (fast pipeline
//! and, with `--generic`, the generic per-pixel pipeline).

use ps2_core::gs::Gs;
use std::time::Instant;

fn ad(regs: &[(u8, u64)]) -> Vec<u8> {
    let mut v = Vec::new();
    let tag: u64 = regs.len() as u64 | (1 << 15) | (1 << 60);
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&0xEu64.to_le_bytes());
    for &(r, d) in regs {
        v.extend_from_slice(&d.to_le_bytes());
        v.extend_from_slice(&(r as u64).to_le_bytes());
    }
    v
}

fn xyz(x: f32, y: f32, z: u32) -> u64 {
    ((x * 16.0) as u64) | (((y * 16.0) as u64) << 16) | ((z as u64) << 32)
}
fn uv(u: f32, v: f32) -> u64 {
    ((u * 16.0) as u64) | (((v * 16.0) as u64) << 16)
}

fn main() {
    let generic = std::env::args().any(|a| a == "--generic");
    if std::env::args().any(|a| a == "--tri") {
        tri_bench(generic);
        return;
    }
    let reps = 60;
    let base: Vec<(u8, u64)> = vec![
        (0x4C, 10 << 16),                                      // FRAME_1 fbp 0 CT32
        (0x4E, 0xa0),                                          // ZBUF_1 Z32, zmsk=0
        (0x18, 0),                                             // XYOFFSET
        (0x40, 639 << 16 | (447u64 << 48)),                    // SCISSOR
        (0x47, 0x30000),                                       // TEST: ZTE, ALWAYS
        (0x42, 0x44),                                          // ALPHA
        (0x14, 0x61),                                          // TEX1: linear
        (0x08, 5),                                             // CLAMP clamp
        // CT24 1024x512 at block 0x2600 (disjoint from frame 0.. and Z 0x1400..)
        (0x06, 0x2600 | (10 << 14) | (1 << 20) | (10 << 26) | (9 << 30) | (1 << 34)),
    ];
    let cases: Vec<(&str, u64, (f32, f32), (f32, f32))> = vec![
        ("flat sprite zwr", 6, (0.0, 0.0), (0.0, 0.0)),
        ("flat sprite blend zwr", 6 | 0x40, (0.0, 0.0), (0.0, 0.0)),
        ("tex bilin sprite 1:1 zwr", 6 | 0x10 | 0x100, (0.5, 0.5), (640.5, 448.5)),
        ("tex bilin sprite 2:1 zwr", 6 | 0x10 | 0x100, (0.5, 0.5), (320.5, 224.5)),
        ("tex bilin sprite blend 1:1 zwr", 6 | 0x10 | 0x40 | 0x100, (0.5, 0.5), (640.5, 448.5)),
        ("tex bilin sprite 0.7 zwr", 6 | 0x10 | 0x100, (0.3, 0.3), (448.3, 313.9)),
    ];
    for (name, prim, a, b) in cases {
        let mut gs = Gs::new();
        gs.generic_only = generic;
        gs.gif_transfer(&ad(&base));
        let pk = ad(&[
            (0x00, prim),
            (0x01, 0x8080_8080 | (0x3F80_0000u64 << 32)),
            (0x03, uv(a.0, a.1)),
            (0x05, xyz(0.0, 0.0, 0)),
            (0x03, uv(b.0, b.1)),
            (0x05, xyz(640.0, 448.0, 0)),
        ]);
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            gs.gif_transfer(&pk);
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:<34} {:>7.2} ns/px", best * 1e9 / (640.0 * 448.0));
    }
    // Perspective triangle pair, textured bilinear, blended, z-tested.
    let mut gs = Gs::new();
    gs.generic_only = generic;
    gs.gif_transfer(&ad(&base));
    gs.gif_transfer(&ad(&[(0x47, 0x50000 | (1 << 16))]));
    let st = |s: f32, t: f32| s.to_bits() as u64 | (t.to_bits() as u64) << 32;
    let q = |q: f32| 0x8080_8080u64 | ((q.to_bits() as u64) << 32);
    let pk = ad(&[
        (0x00, 4 | 0x08 | 0x10 | 0x40),
        (0x02, st(0.0, 0.0)),
        (0x01, q(1.0)),
        (0x05, xyz(0.0, 0.0, 100)),
        (0x02, st(1.0, 0.0)),
        (0x01, q(1.0)),
        (0x05, xyz(640.0, 0.0, 100)),
        (0x02, st(0.0, 0.5)),
        (0x01, q(0.5)),
        (0x05, xyz(0.0, 448.0, 200)),
        (0x02, st(0.5, 0.5)),
        (0x01, q(0.5)),
        (0x05, xyz(640.0, 448.0, 200)),
    ]);
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        gs.gif_transfer(&pk);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:<34} {:>7.2} ns/px", "tex bilin persp tri blend ztest", best * 1e9 / (640.0 * 448.0));

    // BIOS intro-like: strips of 2D quads (~55x29 px) with STQ (constant Q), a 64x64 CT16
    // texture (decoded-texture cache), Gouraud with constant colour, additive FIX blend, Z test
    // GEQUAL without Z write.
    let mut gs = Gs::new();
    gs.generic_only = generic;
    gs.gif_transfer(&ad(&base));
    gs.gif_transfer(&ad(&[
        (0x4E, 0xa0 | (1 << 32)),
        (0x47, 0x50000),
        (0x42, 0x68 | (0x14 << 32)),
        (0x08, 0),
        (0x06, 0x3000 | (1 << 14) | (2 << 20) | (6 << 26) | (6 << 30) | (1 << 34)),
    ]));
    let mut regs = vec![(0x00, 4 | 0x08 | 0x10 | 0x40)];
    let q = 0.0089f32;
    for row in 0..14 {
        for col in 0..12 {
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let x = (col as f32 + dx) * 54.6;
                let y = (row as f32 + dy) * 28.7;
                regs.push((0x02, st((col as f32 + dx) * 0.0044, (row as f32 + dy) * 0.0044)));
                regs.push((0x01, 0x8000_0000 | ((q.to_bits() as u64) << 32)));
                regs.push((if dx == 0.0 && dy == 0.0 { 0x05 } else { 0x05 }, xyz(x, y, 100)));
            }
            // restart the strip for the next quad
            regs.push((0x00, 4 | 0x08 | 0x10 | 0x40));
        }
    }
    let pk = ad(&regs);
    let px = 640.0 * 448.0 * (12.0 * 54.6 / 640.0f64).min(1.0) * (14.0 * 28.7 / 448.0f64).min(1.0);
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t = Instant::now();
        gs.gif_transfer(&pk);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:<34} {:>7.2} ns/px", "intro-like tri strips", best * 1e9 / px);
    println!();
    tri_bench(generic);
}

// ---- 3D-style triangle workloads (`--tri`: only these) --------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Memory map (blocks): frame at 0, Z at page 150, textures from page 300.
const ZBP: u64 = 150;
const TEX_CT32_256: u64 = 300 * 32;
const TEX_CT32_64: u64 = 340 * 32;
const TEX_CT16_64: u64 = 344 * 32;
const TEX_T8_128: u64 = 348 * 32;
const TEX_T4_128: u64 = 352 * 32;
const CLUT32: u64 = 360 * 32;
const CLUT16: u64 = 362 * 32;

#[derive(Clone, Copy, PartialEq)]
enum Mesh {
    List,
    Strip,
    Fan,
}

#[derive(Clone, Copy)]
struct TriCase {
    name: &'static str,
    /// Frame PSM (0 CT32, 1 CT24, 2 CT16) and Z PSM low nibble (0 Z32, 1 Z24, 2 Z16).
    fpsm: u64,
    zpsm: u64,
    /// PRIM bits 3..8 (IIP, TME, FGE, ABE, FST), without the primitive type.
    attr: u64,
    test: u64,
    alpha: u64,
    /// TEX0 (without TW/TH/TFX/TCC: from `tex`), texture index into `texs()`.
    tex: usize,
    tfx: u64,
    lin: bool,
    /// Grid cell size in pixels (two triangles per cell), layers drawn over each other.
    cell: f32,
    layers: u32,
    mesh: Mesh,
    /// Scissor rectangle (x0, y0, x1, y1).
    sc: (u64, u64, u64, u64),
    zmsk: bool,
    dthe: bool,
}

/// (TEX0 without TFX/TCC, width, height) of the benchmark textures.
fn texs() -> [(u64, f32, f32); 5] {
    let t0 = |bp: u64, bw: u64, psm: u64, tw: u64, th: u64| bp | bw << 14 | psm << 20 | tw << 26 | th << 30;
    [
        (t0(TEX_CT32_64, 1, 0, 6, 6), 64.0, 64.0),
        (t0(TEX_CT32_256, 4, 0, 8, 8), 256.0, 256.0),
        (t0(TEX_CT16_64, 1, 2, 6, 6), 64.0, 64.0),
        // CSM1 CLUTs, loaded at TEX0 write (CLD = 1).
        (t0(TEX_T8_128, 2, 0x13, 7, 7) | CLUT32 << 37 | 1 << 61, 128.0, 128.0),
        (t0(TEX_T4_128, 2, 0x14, 7, 7) | CLUT16 << 37 | 2 << 51 | 1 << 61, 128.0, 128.0),
    ]
}

fn image(regs: &[(u8, u64)], data: &[u8]) -> Vec<u8> {
    let mut v = ad(regs);
    let mut d = data.to_vec();
    while d.len() % 16 != 0 {
        d.push(0);
    }
    let tag: u64 = (d.len() / 16) as u64 | (1 << 15) | (2 << 58);
    v.extend_from_slice(&tag.to_le_bytes());
    v.extend_from_slice(&0u64.to_le_bytes());
    v.extend_from_slice(&d);
    v
}

fn upload(gs: &mut Gs, g: &mut Rng, bp: u64, bw: u64, psm: u64, w: u64, h: u64, bits: u64) {
    let data: Vec<u8> = (0..w * h * bits / 8).map(|_| g.next() as u8).collect();
    gs.gif_transfer(&image(&[(0x50, bp << 32 | bw << 48 | psm << 56), (0x51, 0), (0x52, w | h << 32), (0x53, 0)], &data));
}

/// Packed GIF packet with the triangles of case `c`; returns (packet, triangle count).
fn tri_packet(c: &TriCase, g: &mut Rng) -> (Vec<u8>, u64) {
    let tme = c.attr & 0x10 != 0;
    let fst = c.attr & 0x100 != 0;
    let fge = c.attr & 0x20 != 0;
    let (_, tw, th) = texs()[c.tex];
    let zmax: u64 = if c.zpsm == 2 { 0xFFFF } else { 0xFF_FFFF };
    let mut out = Vec::new();
    let mut ntri = 0u64;
    // One vertex: (x, y) in pixels, z, layer-dependent colour.
    let vtx = |q: &mut Vec<u8>, g: &mut Rng, x: f32, y: f32, z: u64| {
        if tme {
            // Texture repeats every 96 px (magnification ~0.7..2.7 depending on the texture).
            let (u, v) = (x / 96.0 * tw, y / 96.0 * th);
            if fst {
                let lo = ((u * 16.0) as u64 & 0x3FFF) | (((v * 16.0) as u64 & 0x3FFF) << 32);
                q.extend_from_slice(&lo.to_le_bytes());
                q.extend_from_slice(&0u64.to_le_bytes());
            } else {
                // Perspective: q varies across the screen.
                let qq = 0.5 + (x + y) / 1100.0;
                let (s, t) = (u / tw * qq, v / th * qq);
                let lo = s.to_bits() as u64 | (t.to_bits() as u64) << 32;
                q.extend_from_slice(&lo.to_le_bytes());
                q.extend_from_slice(&(qq.to_bits() as u64).to_le_bytes());
            }
        }
        let (r, gg, b, a) = (0x40 + g.below(0x60), 0x40 + g.below(0x60), 0x40 + g.below(0x60), 0x30 + g.below(0x60));
        q.extend_from_slice(&(r | gg << 32).to_le_bytes());
        q.extend_from_slice(&(b | a << 32).to_le_bytes());
        let xy = ((x * 16.0) as u64 & 0xFFFF) | (((y * 16.0) as u64 & 0xFFFF) << 32);
        q.extend_from_slice(&xy.to_le_bytes());
        let hi = if fge { (z.min(0xFF_FFFF) << 4) | (g.below(256) << 36) } else { z };
        q.extend_from_slice(&hi.to_le_bytes());
    };
    let nreg = if tme { 3 } else { 2 };
    let regs: u64 = match (tme, fst, fge) {
        (true, true, f) => 0x3 | 0x1 << 4 | (if f { 0x4 } else { 0x5 }) << 8,
        (true, false, f) => 0x2 | 0x1 << 4 | (if f { 0x4 } else { 0x5 }) << 8,
        (false, _, f) => 0x1 | (if f { 0x4 } else { 0x5 }) << 4,
    };
    let tag = |out: &mut Vec<u8>, nloop: u64, prim: u64| {
        let t: u64 = nloop | 1 << 46 | (prim | c.attr) << 47 | (nreg as u64) << 60;
        out.extend_from_slice(&t.to_le_bytes());
        out.extend_from_slice(&regs.to_le_bytes());
    };
    let jit = |g: &mut Rng| (g.below(16) as f32 - 8.0) / 16.0 * (c.cell / 8.0).min(1.0);
    let (cols, rows) = ((640.0 / c.cell) as i32, (448.0 / c.cell) as i32);
    for layer in 0..c.layers {
        // Layer depth band (later layers pass GEQUAL / GREATER about half of the time).
        let zb = |g: &mut Rng| (zmax / 4 + layer as u64 * zmax / 8 + g.below(zmax / 6)).min(zmax);
        let off = layer as f32 * c.cell * 0.37;
        let p = |i: i32, j: i32| (i as f32 * c.cell + off, j as f32 * c.cell + off);
        match c.mesh {
            Mesh::Strip => {
                for j in 0..rows {
                    let mut q = Vec::new();
                    for i in 0..=cols {
                        for jj in [j, j + 1] {
                            let (x, y) = p(i, jj);
                            let z = zb(g);
                            let (jx, jy) = (jit(g), jit(g));
                            vtx(&mut q, g, x + jx, y + jy, z);
                        }
                    }
                    tag(&mut out, 2 * (cols as u64 + 1), 4);
                    out.extend_from_slice(&q);
                    ntri += 2 * cols as u64;
                }
            }
            Mesh::List => {
                let mut q = Vec::new();
                let mut n = 0;
                for j in 0..rows {
                    for i in 0..cols {
                        let (a, b, cc, d) = (p(i, j), p(i + 1, j), p(i, j + 1), p(i + 1, j + 1));
                        for &(x, y) in &[a, b, cc, b, d, cc] {
                            let z = zb(g);
                            let (jx, jy) = (jit(g), jit(g));
                            vtx(&mut q, g, x + jx, y + jy, z);
                        }
                        n += 6;
                        ntri += 2;
                        // NLOOP has 15 bits.
                        if n >= 30000 {
                            tag(&mut out, n, 3);
                            out.extend_from_slice(&q);
                            q.clear();
                            n = 0;
                        }
                    }
                }
                if n > 0 {
                    tag(&mut out, n, 3);
                    out.extend_from_slice(&q);
                }
            }
            Mesh::Fan => {
                // Fans of 8 triangles around the centre of each 2x2 cell block.
                for j in (0..rows - 1).step_by(2) {
                    for i in (0..cols - 1).step_by(2) {
                        let mut q = Vec::new();
                        let (cx, cy) = p(i + 1, j + 1);
                        let z = zb(g);
                        vtx(&mut q, g, cx, cy, z);
                        let ring = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0)];
                        for &(di, dj) in &ring {
                            let (x, y) = p(i + di, j + dj);
                            let z = zb(g);
                            vtx(&mut q, g, x, y, z);
                        }
                        tag(&mut out, 10, 5);
                        out.extend_from_slice(&q);
                        ntri += 8;
                    }
                }
            }
        }
    }
    (out, ntri)
}

fn tri_bench(generic: bool) {
    const GOURAUD: u64 = 0x08;
    const TME: u64 = 0x10;
    const FGE: u64 = 0x20;
    const ABE: u64 = 0x40;
    const FST: u64 = 0x100;
    // TEST: ZTE + GEQUAL / GREATER; ATE GEQUAL 0x40 (FAIL keep: FB_ONLY = 1).
    const ZGE: u64 = 1 << 16 | 2 << 17;
    const ZGT: u64 = 1 << 16 | 3 << 17;
    const ATST: u64 = 1 | 5 << 1 | 0x40 << 4 | 1 << 12;
    const BLEND: u64 = 0x44; // (Cs - Cd) * As + Cd
    const FULL: (u64, u64, u64, u64) = (0, 0, 639, 447);
    let b = TriCase {
        name: "",
        fpsm: 0,
        zpsm: 0,
        attr: GOURAUD,
        test: ZGE,
        alpha: BLEND,
        tex: 0,
        tfx: 0,
        lin: false,
        cell: 12.0,
        layers: 2,
        mesh: Mesh::Strip,
        sc: FULL,
        zmsk: false,
        dthe: false,
    };
    let cases = [
        TriCase { name: "flat list 18px", attr: 0, cell: 6.0, mesh: Mesh::List, ..b },
        TriCase { name: "gouraud strip 72px z24", zpsm: 1, ..b },
        TriCase { name: "gouraud fan 72px", mesh: Mesh::Fan, ..b },
        TriCase { name: "tex near uv mod strip 72px", attr: GOURAUD | TME | FST, ..b },
        TriCase { name: "tex bilin uv mod strip 72px", attr: GOURAUD | TME | FST, lin: true, ..b },
        TriCase { name: "tex bilin stq mod strip 72px", attr: GOURAUD | TME, lin: true, ..b },
        TriCase { name: "tex bilin stq decal 256tex", attr: GOURAUD | TME, lin: true, tex: 1, tfx: 1, ..b },
        TriCase { name: "tex bilin stq highl blend", attr: GOURAUD | TME | ABE, lin: true, tfx: 2, ..b },
        TriCase { name: "tex bilin stq blend atest zgt", attr: GOURAUD | TME | ABE, lin: true, test: ZGT | ATST, ..b },
        TriCase { name: "tex bilin stq fog", attr: GOURAUD | TME | FGE, lin: true, ..b },
        TriCase { name: "tex near uv ct16tex blend", attr: GOURAUD | TME | FST | ABE, tex: 2, ..b },
        TriCase { name: "tex clut t8 bilin stq", attr: GOURAUD | TME, lin: true, tex: 3, ..b },
        TriCase { name: "tex clut t4 near uv atest", attr: GOURAUD | TME | FST, tex: 4, test: ZGE | ATST, ..b },
        TriCase { name: "fb ct16 z16 tex blend dither", fpsm: 2, zpsm: 2, attr: GOURAUD | TME | ABE, lin: true, dthe: true, ..b },
        TriCase { name: "fb ct24 z24 tex", fpsm: 1, zpsm: 1, attr: GOURAUD | TME, lin: true, ..b },
        TriCase { name: "tex bilin stq zgt nozwr", attr: GOURAUD | TME, lin: true, test: ZGT, zmsk: true, ..b },
        TriCase { name: "scissored tex 72px", attr: GOURAUD | TME | FST, sc: (100, 60, 539, 387), ..b },
        TriCase { name: "small tex 8px list", attr: GOURAUD | TME | FST, cell: 4.0, mesh: Mesh::List, ..b },
        TriCase { name: "big tex 200px", attr: GOURAUD | TME, lin: true, cell: 20.0, ..b },
        TriCase { name: "tiny 2px (setup)", attr: GOURAUD | TME | FST, cell: 2.0, layers: 1, mesh: Mesh::List, ..b },
        TriCase { name: "culled (setup only)", attr: GOURAUD | TME | FST, sc: (0, 0, 0, 0), layers: 1, ..b },
    ];
    println!("{:<34} {:>9} {:>8} {:>9} {:>9}", "triangle case", "ns/px", "px/tri", "ns/tri", "tris");
    let args: Vec<String> = std::env::args().collect();
    let dump_dir = args.iter().position(|a| a == "--dump").and_then(|i| args.get(i + 1)).cloned();
    let only = args.iter().position(|a| a == "--case").and_then(|i| args.get(i + 1)).cloned();
    for (ci, c) in cases.iter().enumerate() {
        if only.as_ref().is_some_and(|o| !c.name.contains(o.as_str())) {
            continue;
        }
        let mut gs = Gs::new();
        gs.generic_only = generic;
        if dump_dir.is_some() {
            gs.rec = Some(Vec::new());
        }
        let mut g = Rng(0x9E37_79B9_7F4A_7C15);
        upload(&mut gs, &mut g, TEX_CT32_256, 4, 0, 256, 256, 32);
        upload(&mut gs, &mut g, TEX_CT32_64, 1, 0, 64, 64, 32);
        upload(&mut gs, &mut g, TEX_CT16_64, 1, 2, 64, 64, 16);
        upload(&mut gs, &mut g, TEX_T8_128, 2, 0x13, 128, 128, 8);
        upload(&mut gs, &mut g, TEX_T4_128, 2, 0x14, 128, 128, 4);
        upload(&mut gs, &mut g, CLUT32, 1, 0, 16, 16, 32);
        upload(&mut gs, &mut g, CLUT16, 1, 2, 16, 16, 16);
        let (tex0, _, _) = texs()[c.tex];
        let state = ad(&[
            (0x4C, c.fpsm << 24 | 10 << 16),
            (0x4E, ZBP | c.zpsm << 24 | (c.zmsk as u64) << 32),
            (0x18, 0),
            (0x40, c.sc.0 | c.sc.2 << 16 | c.sc.1 << 32 | c.sc.3 << 48),
            (0x47, c.test),
            (0x42, c.alpha),
            (0x06, tex0 | 1 << 34 | c.tfx << 35),
            (0x14, (c.lin as u64) << 5 | (c.lin as u64) << 6),
            (0x08, 0),
            (0x3D, 0x30_60_90),
            (0x45, c.dthe as u64),
            (0x44, 0x1357_9BDF_0246_8ACE),
            (0x1A, 1),
        ]);
        // Clear frame and Z (untimed): full-screen flat sprite with Z ALWAYS.
        let clear = ad(&[
            (0x40, 639 << 16 | 447 << 48),
            (0x47, 1 << 16 | 1 << 17),
            (0x4E, ZBP | c.zpsm << 24),
            (0x00, 6),
            (0x01, 0x8020_4060),
            (0x05, 0),
            (0x05, 640 << 4 | (448 << 4) << 16),
        ]);
        let (pk, ntri) = tri_packet(c, &mut g);
        let reps = 12;
        let mut best = f64::MAX;
        let mut px = 0;
        for _ in 0..reps {
            gs.gif_transfer(&clear);
            gs.gif_transfer(&state);
            let p0 = gs.prof.pixels[8];
            let t = Instant::now();
            gs.gif_transfer(&pk);
            best = best.min(t.elapsed().as_secs_f64());
            px = gs.prof.pixels[8] - p0;
            if let Some(r) = &mut gs.rec {
                r.push(ps2_core::gs::REC_FRAME);
            }
        }
        if let (Some(d), Some(r)) = (&dump_dir, &gs.rec) {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(format!("{d}/tri{ci:02}.dump"), r).unwrap();
        }
        println!(
            "{:<34} {:>9.2} {:>8.1} {:>9.1} {:>9}",
            c.name,
            if px > 0 { best * 1e9 / px as f64 } else { 0.0 },
            px as f64 / ntri as f64,
            best * 1e9 / ntri as f64,
            ntri
        );
    }
}
