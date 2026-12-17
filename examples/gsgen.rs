//! Synthetic GS recordings for the renderer comparison page (web/gputest.html):
//! `cargo run --release --example gsgen -- <out dir>` writes one recording per test case plus
//! `index.json`. Every case is a deterministic stream of GIF packets (A+D and IMAGE) and
//! privileged register writes in the `bios --gsdump` format, mostly randomised over the feature
//! space of one area (primitive kind, formats, blending, tests, textures, CLUTs, ...).

use std::fmt::Write as _;

const REC_GIF: u8 = 1;
const REC_PRIV: u8 = 2;
const REC_FRAME: u8 = 3;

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
    fn range(&mut self, a: i64, b: i64) -> i64 {
        a + self.below((b - a + 1) as u64) as i64
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
    }
}

struct Rec {
    d: Vec<u8>,
}

impl Rec {
    fn gif(&mut self, q: &[u8]) {
        self.d.push(REC_GIF);
        self.d.push(3);
        self.d.extend_from_slice(&(q.len() as u32).to_le_bytes());
        self.d.extend_from_slice(q);
    }
    fn ad(&mut self, regs: &[(u8, u64)]) {
        let mut q = Vec::new();
        let tag: u64 = regs.len() as u64 | (1 << 15) | (0 << 58) | (1 << 60);
        q.extend_from_slice(&tag.to_le_bytes());
        q.extend_from_slice(&0xEu64.to_le_bytes());
        for &(r, v) in regs {
            q.extend_from_slice(&v.to_le_bytes());
            q.extend_from_slice(&(r as u64).to_le_bytes());
        }
        self.gif(&q);
    }
    fn image(&mut self, data: &[u8]) {
        let mut d = data.to_vec();
        while d.len() % 16 != 0 {
            d.push(0);
        }
        let mut q = Vec::new();
        let tag: u64 = (d.len() / 16) as u64 | (1 << 15) | (2 << 58);
        q.extend_from_slice(&tag.to_le_bytes());
        q.extend_from_slice(&0u64.to_le_bytes());
        q.extend_from_slice(&d);
        self.gif(&q);
    }
    fn privw(&mut self, addr: u32, v: u64) {
        self.d.push(REC_PRIV);
        self.d.extend_from_slice(&(0x1200_0000 | addr).to_le_bytes());
        self.d.extend_from_slice(&v.to_le_bytes());
    }
    fn frame(&mut self) {
        self.d.push(REC_FRAME);
    }
    /// Host->local transfer of `data` into a `w`x`h` rectangle.
    fn upload(&mut self, bp: u32, bw: u32, psm: u32, x: u32, y: u32, w: u32, h: u32, data: &[u8]) {
        self.ad(&[
            (0x50, ((bp as u64) << 32) | ((bw as u64) << 48) | ((psm as u64) << 56)),
            (0x51, ((x as u64) << 32) | ((y as u64) << 48)),
            (0x52, w as u64 | ((h as u64) << 32)),
            (0x53, 0),
        ]);
        self.image(data);
    }
}

const CT32: u32 = 0;
const CT24: u32 = 1;
const CT16: u32 = 2;
const CT16S: u32 = 0xA;
const T8: u32 = 0x13;
const T4: u32 = 0x14;
const T8H: u32 = 0x1B;
const T4HL: u32 = 0x24;
const T4HH: u32 = 0x2C;
const Z32: u32 = 0x30;
const Z24: u32 = 0x31;
const Z16: u32 = 0x32;
const Z16S: u32 = 0x3A;

fn bpp(psm: u32) -> u32 {
    match psm {
        CT24 | Z24 => 24,
        CT16 | CT16S | Z16 | Z16S => 16,
        T8 | T8H => 8,
        T4 | T4HL | T4HH => 4,
        _ => 32,
    }
}

/// Texture memory map (block addresses): display frame at 0 (pages 0..139), Z at page 150,
/// textures from page 300, render-to-texture target at page 400.
const ZBP_PAGE: u64 = 150;
const TEXB: u32 = 300 * 32;
const RTT_PAGE: u64 = 400;

#[derive(Clone, Copy)]
struct Tex {
    bp: u32,
    bw: u32,
    psm: u32,
    tw: u32,
    th: u32,
}

const TEXTURES: [Tex; 9] = [
    Tex { bp: TEXB, bw: 1, psm: CT32, tw: 6, th: 6 },
    Tex { bp: TEXB + 64, bw: 1, psm: CT16, tw: 6, th: 6 },
    Tex { bp: TEXB + 128, bw: 2, psm: T8, tw: 7, th: 6 },
    Tex { bp: TEXB + 192, bw: 2, psm: T4, tw: 7, th: 7 },
    Tex { bp: TEXB + 256, bw: 1, psm: CT24, tw: 6, th: 5 },
    Tex { bp: TEXB, bw: 1, psm: T8H, tw: 6, th: 6 },
    Tex { bp: TEXB, bw: 1, psm: T4HL, tw: 5, th: 6 },
    Tex { bp: TEXB, bw: 1, psm: T4HH, tw: 6, th: 4 },
    Tex { bp: TEXB + 320, bw: 1, psm: CT16S, tw: 6, th: 6 },
];
/// CLUTs: CT32 16x16 at CLUT32, CT16 16x16 at CLUT16 (CSM1), a CT16 row buffer for CSM2.
const CLUT32: u32 = TEXB + 400;
const CLUT16: u32 = TEXB + 420;
const CLUT_ROW: u32 = TEXB + 440;

fn setup(r: &mut Rec, g: &mut Rng, fpsm: u32, zpsm: u32) {
    // Display: circuit 1, 640x448, frame at 0.
    r.privw(0x0000, 1 | (1 << 5) | (0xFF << 8)); // PMODE: EN1, MMOD=1, ALP=255
    r.privw(0x0020, 0); // SMODE2
    r.privw(0x0070, (10 << 9) | ((fpsm as u64) << 15)); // DISPFB1
    r.privw(0x0080, (2559 << 32) | (447 << 44) | (3 << 23)); // DISPLAY1 640 wide (MAGH 4)
    r.privw(0x00E0, 0x203040); // BGCOLOR
    // Textures and CLUTs (random content).
    for t in TEXTURES.iter().filter(|t| !matches!(t.psm, T8H | T4HL | T4HH)) {
        let (w, h) = (1u32 << t.tw, 1u32 << t.th);
        let n = (w * h * bpp(t.psm) / 8) as usize;
        let data: Vec<u8> = (0..n).map(|_| g.next() as u8).collect();
        r.upload(t.bp, t.bw, t.psm, 0, 0, w, h, &data);
    }
    let c: Vec<u8> = (0..1024).map(|_| g.next() as u8).collect();
    r.upload(CLUT32, 1, CT32, 0, 0, 16, 16, &c);
    let c: Vec<u8> = (0..512).map(|_| g.next() as u8).collect();
    r.upload(CLUT16, 1, CT16, 0, 0, 16, 16, &c);
    let c: Vec<u8> = (0..1024).map(|_| g.next() as u8).collect();
    r.upload(CLUT_ROW, 2, CT16, 0, 0, 128, 4, &c);
    // Common drawing state; clear frame and Z.
    r.ad(&[
        (0x4C, ((fpsm as u64) << 24) | (10 << 16)),
        (0x4E, ZBP_PAGE | (((zpsm & 0xF) as u64) << 24)),
        (0x40, (639 << 16) | (447 << 48)),
        (0x18, 0),
        (0x1A, 1), // PRMODECONT
        (0x47, 0),
        (0x42, 0),
        (0x45, 0),
        (0x46, 1),
        (0x00, 6),
        (0x01, 0x80_20_40_10),
        (0x05, 0),
        (0x05, (640 << 4) | ((448u64 << 4) << 16)),
    ]);
    r.ad(&[
        (0x4C, ((ZBP_PAGE as u64) << 0) | ((zpsm as u64 & 0x3F) << 24) | (10 << 16)),
        (0x00, 6),
        (0x01, 0),
        (0x05, 0),
        (0x05, (640 << 4) | ((448u64 << 4) << 16)),
        (0x4C, ((fpsm as u64) << 24) | (10 << 16)),
    ]);
}

#[derive(Clone, Copy)]
struct Opts {
    kinds: &'static [u64],
    tex_pct: u64,
    blend_pct: u64,
    test_pct: u64,
    mask_pct: u64,
    fog_pct: u64,
    stq_pct: u64,
    texs: &'static [usize],
    prims: u32,
    frames: u32,
    big: bool,
}

/// Random drawing state + primitives.
fn fuzz(r: &mut Rec, g: &mut Rng, fpsm: u32, zpsm: u32, o: Opts) {
    let zbits: u32 = match zpsm {
        Z16 | Z16S => 16,
        Z24 => 24,
        _ => 32,
    };
    for _ in 0..o.prims {
        let kind = g.pick(o.kinds);
        let tme = g.chance(o.tex_pct);
        let abe = g.chance(o.blend_pct);
        let fge = g.chance(o.fog_pct);
        let iip = g.chance(70);
        let fst = !g.chance(o.stq_pct);
        let prim = kind | (iip as u64) << 3 | (tme as u64) << 4 | (fge as u64) << 5 | (abe as u64) << 6 | (fst as u64) << 8;
        let mut regs: Vec<(u8, u64)> = Vec::new();
        // Tests.
        let mut test = 0u64;
        if g.chance(o.test_pct) {
            if g.chance(50) {
                test |= 1 | (g.below(8) << 1) | (g.below(256) << 4) | (g.below(4) << 12);
            }
            if g.chance(30) {
                test |= (1 << 14) | (g.below(2) << 15);
            }
        }
        let zte = g.chance(o.test_pct);
        if zte {
            test |= (1 << 16) | (g.range(1, 3) as u64) << 17;
        }
        regs.push((0x47, test));
        let zmsk = !g.chance(60);
        regs.push((0x4E, ZBP_PAGE | (((zpsm & 0xF) as u64) << 24) | ((zmsk as u64) << 32)));
        regs.push((0x42, g.below(4) | g.below(4) << 2 | g.below(4) << 4 | g.below(4) << 6 | g.below(256) << 32));
        regs.push((0x49, g.chance(15) as u64));
        regs.push((0x4A, g.chance(15) as u64));
        regs.push((0x46, !g.chance(20) as u64));
        regs.push((0x45, g.chance(30) as u64));
        regs.push((0x44, g.next()));
        regs.push((0x3D, g.below(1 << 24)));
        let fbmsk = if g.chance(o.mask_pct) { g.next() & 0xFFFF_FFFF & if g.chance(50) { 0xFF00_0000 } else { 0x0F0F_F8F8 } } else { 0 };
        regs.push((0x4C, ((fpsm as u64) << 24) | (10 << 16) | (fbmsk << 32)));
        if g.chance(o.mask_pct) {
            let x0 = g.below(600);
            let y0 = g.below(400);
            regs.push((0x40, x0 | (y0 << 32) | ((x0 + g.below(300)).min(639) << 16) | ((y0 + g.below(200)).min(447) << 48)));
            regs.push((0x22, g.below(4)));
        } else {
            regs.push((0x40, (639 << 16) | (447 << 48)));
            regs.push((0x22, 0));
        }
        let ofs = if g.chance(10) { (g.below(64) << 4, g.below(64) << 4) } else { (0, 0) };
        regs.push((0x18, ofs.0 | (ofs.1 << 32)));
        regs.push((0x3B, g.below(256) | (g.below(2) << 15) | (g.below(256) << 32)));
        let t = TEXTURES[g.pick(o.texs)];
        if tme {
            let indexed = matches!(t.psm, T8 | T4 | T8H | T4HL | T4HH);
            let (cbp, cpsm, csm) = match g.below(3) {
                0 => (CLUT32, CT32, 0u64),
                1 => (CLUT16, g.pick(&[CT16, CT16S]), 0),
                _ => (CLUT_ROW, CT16, 1),
            };
            let cbp = if csm == 0 && cpsm == CT16S { CLUT16 } else { cbp };
            let csa = g.below(32);
            let cld = if indexed { g.pick(&[1u64, 1, 2, 4]) } else { 0 };
            regs.push((0x1C, 2 | (g.below(4) << 6) | (g.below(4) << 12)));
            let tex0 = t.bp as u64
                | (t.bw as u64) << 14
                | (t.psm as u64) << 20
                | (t.tw as u64) << 26
                | (t.th as u64) << 30
                | g.below(2) << 34
                | g.below(4) << 35
                | (cbp as u64) << 37
                | (cpsm as u64) << 51
                | csm << 55
                | csa << 56
                | cld << 61;
            regs.push((0x06, tex0));
            let wms = g.below(4);
            let wmt = g.below(4);
            let lim = |g: &mut Rng, sz: u32| {
                let a = g.below(1 << sz);
                let b = g.below(1 << sz);
                (a.min(b), a.max(b))
            };
            let (minu, maxu) = lim(g, t.tw);
            let (minv, maxv) = lim(g, t.th);
            let (minu, maxu) = if wms == 3 { ((1 << t.tw) - 1 & g.next() as u32 as u64 | 0x0F, g.below(1 << t.tw) & !0x0F) } else { (minu, maxu) };
            let (minv, maxv) = if wmt == 3 { ((1 << t.th) - 1 & g.next() as u32 as u64 | 0x07, g.below(1 << t.th) & !0x07) } else { (minv, maxv) };
            regs.push((0x08, wms | wmt << 2 | minu << 4 | maxu << 14 | minv << 24 | maxv << 34));
            let lin = g.chance(50);
            regs.push((0x14, 1 | (lin as u64) << 5 | (g.below(4) as u64) << 6));
        }
        regs.push((0x00, prim));
        let nv = match kind {
            0 => 1,
            1 => 2,
            2 => 2 + g.below(4),
            3 => 3,
            4 | 5 => 3 + g.below(4),
            _ => 2,
        };
        let span: i64 = if o.big { 700 } else { 150 };
        let cx = g.range(-40, 680);
        let cy = g.range(-40, 490);
        let (tw, th) = (1i64 << t.tw, 1i64 << t.th);
        for _ in 0..nv {
            let x = ((cx + g.range(-span / 2, span / 2)) * 16 + g.range(0, 15)) + ofs.0 as i64;
            let y = ((cy + g.range(-span / 2, span / 2)) * 16 + g.range(0, 15)) + ofs.1 as i64;
            let z = if zbits == 32 { g.next() & 0xFFFF_FFFF } else { g.below(1 << zbits) };
            let z = if g.chance(30) { 0x8000u64.min(z) } else { z };
            let q = if fst { 1.0f32 } else { 0.25 + g.below(1000) as f32 / 500.0 };
            let u = g.range(-tw / 2, tw + tw / 2) * 16 + g.range(0, 15);
            let v = g.range(-th / 2, th + th / 2) * 16 + g.range(0, 15);
            let s = (u as f32 / 16.0 / tw as f32) * q;
            let tt = (v as f32 / 16.0 / th as f32) * q;
            let rgba = g.next() & 0xFFFF_FFFF;
            regs.push((0x01, rgba | ((q.to_bits() as u64) << 32)));
            if fst {
                regs.push((0x03, (u as u64 & 0x3FFF) | ((v as u64 & 0x3FFF) << 16)));
            } else {
                regs.push((0x02, s.to_bits() as u64 | ((tt.to_bits() as u64) << 32)));
            }
            let xy = (x.clamp(0, 0xFFFF) as u64) | ((y.clamp(0, 0xFFFF) as u64) << 16);
            if fge || g.chance(20) {
                let zz = if zbits == 32 { z & 0xFF_FFFF } else { z.min(0xFF_FFFF) };
                regs.push((0x04, xy | (zz << 32) | (g.below(256) << 56)));
            } else {
                regs.push((0x05, xy | (z << 32)));
            }
        }
        r.ad(&regs);
    }
}

/// Render-to-texture feedback, local->local copies, CLUT loads from rendered memory and the
/// blur pattern (sprites sampling one buffer while writing another, back and forth).
fn feedback(r: &mut Rec, g: &mut Rng, frames: u32) {
    let rtt = RTT_PAGE as u32 * 32;
    for _ in 0..frames {
        // 1. Draw random gouraud sprites/triangles into a 128x128 target.
        for _ in 0..20 {
            let x0 = g.below(120) * 16;
            let y0 = g.below(120) * 16;
            r.ad(&[
                (0x4C, RTT_PAGE | (2 << 16)),
                (0x40, (127 << 16) | (127 << 48)),
                (0x47, 0),
                (0x00, 6 | (g.chance(50) as u64) << 6),
                (0x42, 0x44 | (0x60 << 32)),
                (0x01, g.next() & 0xFFFF_FFFF),
                (0x05, x0 | (y0 << 16)),
                (0x05, (x0 + g.range(16, 64) as u64 * 16) | ((y0 + g.range(16, 64) as u64 * 16) << 16)),
            ]);
        }
        // 2. Copy part of it within VRAM (local->local), and load a CLUT from rendered memory.
        r.ad(&[
            (0x50, (rtt as u64) | (2 << 16) | ((TEXB as u64 + 600) << 32) | (1 << 48)),
            (0x51, 8 | (8 << 16) | (0 << 32) | (0 << 48)),
            (0x52, 64 | (64 << 32)),
            (0x53, 2),
        ]);
        // 3. Blur passes: rtt -> frame (scaled, bilinear), frame -> rtt, frame again.
        for pass in 0..4 {
            let (src, sbw, dst) = if pass % 2 == 0 { (rtt, 2u64, 0u64) } else { (0u32, 10u64, RTT_PAGE) };
            r.ad(&[
                (0x4C, dst | if dst == 0 { 10 << 16 } else { 2 << 16 }),
                (0x40, if dst == 0 { (639 << 16) | (447 << 48) } else { (127 << 16) | (127 << 48) }),
                (0x06, src as u64 | (sbw << 14) | (7 << 26) | (7 << 30) | (1 << 34)),
                (0x08, 1 | (1 << 2)),
                (0x14, 1 | (1 << 5) | (1 << 6)),
                (0x00, 6 | (1 << 4) | (1 << 6) | (1 << 8)),
                (0x42, 0x48 | (0x40 << 32)),
                (0x01, 0x80_80_80_80),
                (0x03, g.below(8) | (g.below(8) << 16)),
                (0x05, 0),
                (0x03, (128 * 16 - g.below(16)) | ((128 * 16 - g.below(16)) << 16)),
                (0x05, if dst == 0 { (640 << 4) | ((448u64 << 4) << 16) } else { (128 << 4) | ((128u64 << 4) << 16) }),
            ]);
        }
        // 4. Indexed texture whose CLUT comes from the rendered target, drawn with a sprite.
        r.ad(&[
            (0x4C, 10 << 16),
            (0x40, (639 << 16) | (447 << 48)),
            (0x06, (TEXB as u64 + 128) | (2 << 14) | ((T8 as u64) << 20) | (7 << 26) | (6 << 30) | (1 << 34) | (1 << 35) | ((rtt as u64) << 37) | (1 << 61)),
            (0x08, 0),
            (0x14, 1),
            (0x00, 6 | (1 << 4) | (1 << 8)),
            (0x03, 0),
            (0x05, (100 << 4) | ((100u64 << 4) << 16)),
            (0x03, (128 * 16) | ((64 * 16) << 16)),
            (0x05, (356 << 4) | ((228u64 << 4) << 16)),
            // The copied block, as a CT32 texture.
            (0x06, (TEXB as u64 + 600) | (1 << 14) | (6 << 26) | (6 << 30) | (1 << 34) | (1 << 35)),
            (0x03, 0),
            (0x05, (400 << 4) | ((300u64 << 4) << 16)),
            (0x03, (64 * 16) | ((64 * 16) << 16)),
            (0x05, (528 << 4) | ((428u64 << 4) << 16)),
        ]);
        r.frame();
    }
}

fn main() {
    let dir = std::env::args().nth(1).expect("usage: gsgen <out dir>");
    std::fs::create_dir_all(&dir).unwrap();
    const ALL_TEX: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8];
    let base = Opts {
        kinds: &[6],
        tex_pct: 0,
        blend_pct: 0,
        test_pct: 0,
        mask_pct: 0,
        fog_pct: 0,
        stq_pct: 0,
        texs: ALL_TEX,
        prims: 150,
        frames: 3,
        big: false,
    };
    let cases: Vec<(&str, u32, u32, Opts)> = vec![
        ("sprite-flat", CT32, Z32, base),
        ("sprite-blend", CT32, Z32, Opts { blend_pct: 100, ..base }),
        ("sprite-tests", CT32, Z24, Opts { test_pct: 100, ..base }),
        ("sprite-masks-scissor", CT32, Z32, Opts { mask_pct: 100, blend_pct: 50, ..base }),
        ("sprite-tex-ct32", CT32, Z32, Opts { tex_pct: 100, texs: &[0, 4], ..base }),
        ("sprite-tex-ct16", CT32, Z32, Opts { tex_pct: 100, texs: &[1, 8], ..base }),
        ("sprite-tex-indexed", CT32, Z32, Opts { tex_pct: 100, texs: &[2, 3, 5, 6, 7], ..base }),
        ("sprite-tex-stq", CT32, Z32, Opts { tex_pct: 100, stq_pct: 100, ..base }),
        ("sprite-fog-all", CT32, Z32, Opts { tex_pct: 50, fog_pct: 100, blend_pct: 50, test_pct: 50, mask_pct: 30, ..base }),
        ("fb-ct24", CT24, Z24, Opts { tex_pct: 50, blend_pct: 50, test_pct: 50, mask_pct: 30, ..base }),
        ("fb-ct16-dither", CT16, Z16, Opts { tex_pct: 50, blend_pct: 50, test_pct: 50, mask_pct: 30, ..base }),
        ("fb-ct16s-z16s", CT16S, Z16S, Opts { tex_pct: 50, blend_pct: 50, test_pct: 50, mask_pct: 30, ..base }),
        ("points", CT32, Z32, Opts { kinds: &[0], tex_pct: 50, blend_pct: 50, test_pct: 50, fog_pct: 30, prims: 2000, ..base }),
        ("lines", CT32, Z32, Opts { kinds: &[1, 2], tex_pct: 50, blend_pct: 50, test_pct: 50, fog_pct: 30, stq_pct: 30, ..base }),
        ("tri-flat-gouraud", CT32, Z32, Opts { kinds: &[3, 4, 5], ..base }),
        ("tri-blend-tests", CT32, Z24, Opts { kinds: &[3, 4, 5], blend_pct: 70, test_pct: 70, fog_pct: 30, ..base }),
        ("tri-tex-uv", CT32, Z32, Opts { kinds: &[3, 4, 5], tex_pct: 100, ..base }),
        ("tri-tex-stq", CT32, Z32, Opts { kinds: &[3, 4, 5], tex_pct: 100, stq_pct: 100, ..base }),
        ("tri-big-ct16", CT16, Z16, Opts { kinds: &[3, 4, 5], tex_pct: 50, blend_pct: 50, test_pct: 50, big: true, prims: 40, ..base }),
        ("mixed-all", CT32, Z32, Opts { kinds: &[0, 1, 2, 3, 4, 5, 6], tex_pct: 50, blend_pct: 50, test_pct: 50, mask_pct: 20, fog_pct: 20, stq_pct: 30, prims: 300, ..base }),
    ];
    let mut index = String::from("[\n");
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    for (name, fpsm, zpsm, o) in &cases {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut g = Rng(seed | 1);
        let mut r = Rec { d: Vec::new() };
        setup(&mut r, &mut g, *fpsm, *zpsm);
        for _ in 0..o.frames {
            fuzz(&mut r, &mut g, *fpsm, *zpsm, *o);
            r.frame();
        }
        std::fs::write(format!("{dir}/{name}.dump"), &r.d).unwrap();
        let _ = writeln!(index, "  {{\"name\": \"{name}\", \"file\": \"{name}.dump\", \"frames\": {}}},", o.frames);
    }
    let mut g = Rng(0xFEED_F00D);
    let mut r = Rec { d: Vec::new() };
    setup(&mut r, &mut g, CT32, Z32);
    feedback(&mut r, &mut g, 4);
    std::fs::write(format!("{dir}/feedback.dump"), &r.d).unwrap();
    index.push_str("  {\"name\": \"feedback-copy-clut\", \"file\": \"feedback.dump\", \"frames\": 4}\n]\n");
    std::fs::write(format!("{dir}/index.json"), index).unwrap();
    println!("{} cases written to {dir}", cases.len() + 1);
}
