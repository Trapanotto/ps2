use super::regs::csm1_swap;
use super::vram::*;
use super::Gs;

#[derive(Default)]
struct Pk(Vec<u8>);

impl Pk {
    fn qw(&mut self, lo: u64, hi: u64) -> &mut Self {
        self.0.extend_from_slice(&lo.to_le_bytes());
        self.0.extend_from_slice(&hi.to_le_bytes());
        self
    }
    #[allow(clippy::too_many_arguments)]
    fn tag(&mut self, nloop: u64, eop: bool, pre: bool, prim: u64, flg: u64, nreg: u64, regs: u64) -> &mut Self {
        let lo = nloop
            | (eop as u64) << 15
            | (pre as u64) << 46
            | prim << 47
            | flg << 58
            | (nreg & 0xF) << 60;
        self.qw(lo, regs)
    }
}

/// A complete A+D packet writing `regs` in order.
fn ad(regs: &[(u8, u64)]) -> Vec<u8> {
    let mut p = Pk::default();
    p.tag(regs.len() as u64, true, false, 0, 0, 1, 0xE);
    for &(r, v) in regs {
        p.qw(v, r as u64);
    }
    p.0
}

fn xyz(x: u32, y: u32, z: u32) -> u64 {
    ((x << 4) as u64) | (((y << 4) as u64) << 16) | ((z as u64) << 32)
}
fn rgba(r: u8, g: u8, b: u8, a: u8) -> u64 {
    r as u64 | (g as u64) << 8 | (b as u64) << 16 | (a as u64) << 24 | (0x3F80_0000u64 << 32)
}

const PRIM: u8 = 0x00;
const RGBAQ: u8 = 0x01;
const UV: u8 = 0x03;
const XYZ2: u8 = 0x05;
const TEX0_1: u8 = 0x06;
const XYOFFSET_1: u8 = 0x18;
const SCISSOR_1: u8 = 0x40;
const ALPHA_1: u8 = 0x42;
const TEST_1: u8 = 0x47;
const FRAME_1: u8 = 0x4C;
const ZBUF_1: u8 = 0x4E;
const BITBLTBUF: u8 = 0x50;
const TRXPOS: u8 = 0x51;
const TRXREG: u8 = 0x52;
const TRXDIR: u8 = 0x53;
const FINISH: u8 = 0x61;

fn scissor(x0: u64, y0: u64, x1: u64, y1: u64) -> u64 {
    x0 | x1 << 16 | y0 << 32 | y1 << 48
}

/// 640x448 CT32 frame at 0, no Z, full scissor.
fn setup() -> Gs {
    let mut gs = Gs::new();
    gs.gif_transfer(&ad(&[
        (FRAME_1, 10 << 16),
        (ZBUF_1, 1 << 32),
        (XYOFFSET_1, 0),
        (SCISSOR_1, scissor(0, 0, 639, 447)),
        (TEST_1, 0),
    ]));
    gs
}

fn px(gs: &Gs, x: u32, y: u32) -> u32 {
    read_pixel(&gs.vram, PSMCT32, 0, 10, x, y)
}

#[allow(clippy::too_many_arguments)]
fn sprite(gs: &mut Gs, prim: u64, c: u64, x0: u32, y0: u32, x1: u32, y1: u32, z: u32) {
    gs.gif_transfer(&ad(&[(PRIM, prim), (RGBAQ, c), (XYZ2, xyz(x0, y0, z)), (XYZ2, xyz(x1, y1, z))]));
}

#[test]
fn swizzle_tables_match_reference() {
    // Spot checks against the GS manual / reference column tables.
    let c8: [u32; 8] = [33, 37, 49, 53, 1, 5, 17, 21];
    for (x, &e) in c8.iter().enumerate() {
        assert_eq!(super::vram::col8(x as u32, 2), e);
    }
    assert_eq!(super::vram::col8(0, 4), 96);
    assert_eq!(super::vram::col8(15, 15), 255);
    let c4: [u32; 4] = [129, 137, 161, 169];
    for (x, &e) in c4.iter().enumerate() {
        assert_eq!(super::vram::col4(x as u32, 6), e);
    }
    assert_eq!(super::vram::col4(31, 15), 511);
    assert_eq!(super::vram::col16(8, 0), 1);
    assert_eq!(super::vram::col16(15, 7), 127);
    assert_eq!(super::vram::col32(7, 7), 63);
    let s = swizzle(PSMCT32);
    assert_eq!(s.addr(0, 10, 8, 0), 64);
    assert_eq!(s.addr(0, 10, 0, 8), 128);
    assert_eq!(s.addr(0, 10, 64, 0), 2048);
    assert_eq!(s.addr(0, 10, 0, 32), 2048 * 10);
    assert_eq!(swizzle(PSMZ32).addr(0, 10, 0, 0), 24 * 64);
    // Every layout is a bijection over one page.
    for psm in [PSMCT32, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMZ32, PSMZ16, PSMZ16S] {
        let (pw, ph) = match psm {
            PSMCT32 | PSMZ32 => (64, 32),
            PSMT8 => (128, 64),
            PSMT4 => (128, 128),
            _ => (64, 64),
        };
        let s = swizzle(psm);
        let mut seen = vec![false; (pw * ph) as usize];
        for y in 0..ph {
            for x in 0..pw {
                let a = s.addr(0, pw / 64, x, y) as usize;
                assert!(!seen[a], "psm {psm:#x} dup at {x},{y}");
                seen[a] = true;
            }
        }
    }
}

#[test]
fn flat_sprite_fill_and_display() {
    let mut gs = setup();
    sprite(&mut gs, 6, rgba(0x10, 0x20, 0x30, 0x80), 16, 16, 48, 40, 0);
    assert_eq!(px(&gs, 16, 16), 0x8030_2010);
    assert_eq!(px(&gs, 47, 39), 0x8030_2010);
    assert_eq!(px(&gs, 48, 39), 0);
    assert_eq!(px(&gs, 47, 40), 0);
    assert_eq!(px(&gs, 15, 16), 0);

    // PMODE: EN1, MMOD, ALP=0xFF. DISPFB1: FBW=10 CT32. DISPLAY1: DW=2559 MAGH=3 DH=447.
    gs.write_priv(0x1200_0000, 1 | (1 << 5) | (0xFF << 8));
    gs.write_priv(0x1200_0070, 10 << 9);
    gs.write_priv(0x1200_0080, (3 << 23) | (2559u64 << 32) | (447u64 << 44));
    let mut out = Vec::new();
    let (w, h) = gs.render_display(&mut out);
    assert_eq!((w, h), (640, 448));
    let i = ((20 * w + 20) * 4) as usize;
    assert_eq!(&out[i..i + 4], &[0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(&out[0..4], &[0, 0, 0, 0xFF]);
}

#[test]
fn disabled_display_is_black() {
    let mut gs = Gs::new();
    let mut out = Vec::new();
    assert_eq!(gs.render_display(&mut out), (640, 448));
    assert_eq!(out.len(), 640 * 448 * 4);
}

#[test]
fn gouraud_triangle() {
    let mut gs = setup();
    gs.gif_transfer(&ad(&[
        (PRIM, 3 | 8),
        (RGBAQ, rgba(255, 0, 0, 0x80)),
        (XYZ2, xyz(0, 0, 0)),
        (RGBAQ, rgba(0, 255, 0, 0x80)),
        (XYZ2, xyz(200, 0, 0)),
        (RGBAQ, rgba(0, 0, 255, 0x80)),
        (XYZ2, xyz(0, 200, 0)),
    ]));
    let c = px(&gs, 50, 50);
    let (r, g, b) = (c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF);
    assert!((126..=128).contains(&r), "r={r}");
    assert!((62..=64).contains(&g), "g={g}");
    assert!((62..=64).contains(&b), "b={b}");
    assert_eq!(px(&gs, 0, 0) & 0xFF, 255);
    // Hypotenuse x+y=200: pixel (100,100) lies on a right/bottom edge -> not drawn.
    assert_eq!(px(&gs, 100, 100), 0);
    assert_ne!(px(&gs, 99, 100), 0);
    assert_eq!(px(&gs, 101, 100), 0);
}

#[test]
fn triangle_strip_shares_edges_without_overlap() {
    let mut gs = setup();
    // Additive blend: overlapping pixels would get 2x.
    gs.gif_transfer(&ad(&[
        (ALPHA_1, (2 << 2) | (2 << 4) | (1 << 6) | (0x80u64 << 32)),
        (PRIM, 4 | 0x40),
        (RGBAQ, rgba(10, 10, 10, 0x80)),
        (XYZ2, xyz(0, 0, 0)),
        (XYZ2, xyz(30, 0, 0)),
        (XYZ2, xyz(0, 30, 0)),
        (XYZ2, xyz(30, 30, 0)),
    ]));
    for y in 0..30 {
        for x in 0..30 {
            assert_eq!(px(&gs, x, y) & 0xFF, 10, "pixel {x},{y}");
        }
    }
    assert_eq!(px(&gs, 30, 5), 0);
    assert_eq!(px(&gs, 5, 30), 0);
}

#[test]
fn scissor_clips() {
    let mut gs = setup();
    gs.gif_transfer(&ad(&[(SCISSOR_1, scissor(10, 10, 19, 19))]));
    sprite(&mut gs, 6, rgba(1, 2, 3, 4), 0, 0, 100, 100, 0);
    assert_ne!(px(&gs, 10, 10), 0);
    assert_ne!(px(&gs, 19, 19), 0);
    assert_eq!(px(&gs, 9, 10), 0);
    assert_eq!(px(&gs, 20, 19), 0);
    assert_eq!(px(&gs, 19, 20), 0);
}

#[test]
fn xyoffset_applies() {
    let mut gs = setup();
    gs.gif_transfer(&ad(&[(XYOFFSET_1, (2048 << 4) | ((2048u64 << 4) << 32))]));
    sprite(&mut gs, 6, rgba(9, 9, 9, 9), 2048 + 4, 2048 + 4, 2048 + 6, 2048 + 6, 0);
    assert_ne!(px(&gs, 4, 4), 0);
    assert_ne!(px(&gs, 5, 5), 0);
    assert_eq!(px(&gs, 6, 6), 0);
}

#[test]
fn alpha_blend() {
    let mut gs = setup();
    sprite(&mut gs, 6, rgba(0, 0, 200, 0x80), 0, 0, 8, 8, 0);
    // (Cs - Cd) * As >> 7 + Cd
    gs.gif_transfer(&ad(&[(ALPHA_1, (1 << 2) | (1 << 6))]));
    sprite(&mut gs, 6 | 0x40, rgba(200, 0, 0, 0x40), 0, 0, 8, 8, 0);
    assert_eq!(px(&gs, 3, 3), 0x4064_0064);
}

#[test]
fn alpha_test_fail_modes() {
    let mut gs = setup();
    sprite(&mut gs, 6, rgba(1, 1, 1, 0x80), 0, 0, 4, 4, 0);
    // ATE, ATST=GREATER(6), AREF=0x50, AFAIL=KEEP -> pixel with A=0x40 rejected.
    gs.gif_transfer(&ad(&[(TEST_1, 1 | (6 << 1) | (0x50 << 4))]));
    sprite(&mut gs, 6, rgba(9, 9, 9, 0x40), 0, 0, 4, 4, 0);
    assert_eq!(px(&gs, 1, 1), 0x8001_0101);
    // AFAIL=RGB_ONLY -> rgb written, alpha kept.
    gs.gif_transfer(&ad(&[(TEST_1, 1 | (6 << 1) | (0x50 << 4) | (3 << 12))]));
    sprite(&mut gs, 6, rgba(9, 9, 9, 0x40), 0, 0, 4, 4, 0);
    assert_eq!(px(&gs, 1, 1), 0x8009_0909);
}

#[test]
fn depth_test() {
    let mut gs = setup();
    let zbp = 200u64;
    // Clear Z to 0 with ZTST=ALWAYS.
    gs.gif_transfer(&ad(&[(ZBUF_1, zbp), (TEST_1, (1 << 16) | (1 << 17))]));
    sprite(&mut gs, 6, rgba(0, 0, 0, 0), 0, 0, 16, 16, 0);
    assert_eq!(read_pixel(&gs.vram, PSMZ32, (zbp as u32) << 5, 10, 3, 3), 0);
    // GEQUAL
    gs.gif_transfer(&ad(&[(TEST_1, (1 << 16) | (2 << 17))]));
    sprite(&mut gs, 6, rgba(255, 0, 0, 0x80), 0, 0, 16, 16, 100);
    assert_eq!(px(&gs, 3, 3), 0x8000_00FF);
    sprite(&mut gs, 6, rgba(0, 255, 0, 0x80), 0, 0, 16, 16, 50);
    assert_eq!(px(&gs, 3, 3), 0x8000_00FF);
    sprite(&mut gs, 6, rgba(0, 0, 255, 0x80), 0, 0, 16, 16, 200);
    assert_eq!(px(&gs, 3, 3), 0x80FF_0000);
    assert_eq!(read_pixel(&gs.vram, PSMZ32, (zbp as u32) << 5, 10, 3, 3), 200);
    // ZMSK: test but no update.
    gs.gif_transfer(&ad(&[(ZBUF_1, zbp | (1 << 32))]));
    sprite(&mut gs, 6, rgba(0, 0, 1, 0x80), 0, 0, 16, 16, 300);
    assert_eq!(read_pixel(&gs.vram, PSMZ32, (zbp as u32) << 5, 10, 3, 3), 200);
    assert_eq!(px(&gs, 3, 3), 0x8001_0000);
}

fn upload(gs: &mut Gs, dbp: u64, dbw: u64, dpsm: u64, w: u64, h: u64, data: &[u8]) {
    assert_eq!(data.len() % 16, 0);
    gs.gif_transfer(&ad(&[
        (BITBLTBUF, (dbp << 32) | (dbw << 48) | (dpsm << 56)),
        (TRXPOS, 0),
        (TRXREG, w | (h << 32)),
        (TRXDIR, 0),
    ]));
    let mut p = Pk::default();
    p.tag((data.len() / 16) as u64, true, false, 0, 2, 0, 0);
    p.0.extend_from_slice(data);
    gs.gif_transfer(&p.0);
}

#[test]
fn image_upload_and_textured_sprite_ct32() {
    let mut gs = setup();
    let tbp = 0x2000u64;
    let mut data = Vec::new();
    for y in 0..8u32 {
        for x in 0..8u32 {
            data.extend_from_slice(&(0xFF00_0000 | (y << 8) | x).to_le_bytes());
        }
    }
    upload(&mut gs, tbp, 1, 0, 8, 8, &data);
    assert_eq!(read_pixel(&gs.vram, PSMCT32, tbp as u32, 1, 5, 6), 0xFF00_0605);
    // TEX0: TBP, TBW=1, CT32, TW=TH=3, TCC=1, TFX=DECAL
    let tex0 = tbp | (1 << 14) | (3 << 26) | (3 << 30) | (1 << 34) | (1 << 35);
    gs.gif_transfer(&ad(&[
        (TEX0_1, tex0),
        (PRIM, 6 | 0x10 | 0x100),
        (UV, 0),
        (XYZ2, xyz(0, 0, 0)),
        (UV, (8 << 4) | ((8 << 4) << 16)),
        (XYZ2, xyz(8, 8, 0)),
    ]));
    assert_eq!(px(&gs, 3, 5), 0xFF00_0503);
    assert_eq!(px(&gs, 7, 7), 0xFF00_0707);
    assert_eq!(px(&gs, 0, 0), 0xFF00_0000);
    // MODULATE with vertex color 0x40 halves the texel (128 = 1.0).
    let tex0m = tbp | (1 << 14) | (3 << 26) | (3 << 30) | (1 << 34);
    gs.gif_transfer(&ad(&[
        (TEX0_1, tex0m),
        (PRIM, 6 | 0x10 | 0x100),
        (RGBAQ, rgba(0x40, 0x40, 0x40, 0x80)),
        (UV, 0),
        (XYZ2, xyz(16, 0, 0)),
        (UV, (8 << 4) | ((8 << 4) << 16)),
        (XYZ2, xyz(24, 8, 0)),
    ]));
    assert_eq!(px(&gs, 16 + 6, 4), 0xFF00_0203);
}

#[test]
fn stq_textured_triangle() {
    let mut gs = setup();
    let tbp = 0x2000u64;
    let mut data = Vec::new();
    for y in 0..16u32 {
        for x in 0..16u32 {
            data.extend_from_slice(&(0x8000_0000 | (y << 8) | x).to_le_bytes());
        }
    }
    upload(&mut gs, tbp, 1, 0, 16, 16, &data);
    let tex0 = tbp | (1 << 14) | (4 << 26) | (4 << 30) | (1 << 35);
    let st = |s: f32, t: f32| s.to_bits() as u64 | (t.to_bits() as u64) << 32;
    gs.gif_transfer(&ad(&[
        (TEX0_1, tex0),
        (PRIM, 4 | 0x10),
        (RGBAQ, rgba(0x80, 0x80, 0x80, 0x80)),
        (0x02, st(0.0, 0.0)),
        (XYZ2, xyz(0, 0, 0)),
        (0x02, st(1.0, 0.0)),
        (XYZ2, xyz(16, 0, 0)),
        (0x02, st(0.0, 1.0)),
        (XYZ2, xyz(0, 16, 0)),
        (0x02, st(1.0, 1.0)),
        (XYZ2, xyz(16, 16, 0)),
    ]));
    for (x, y) in [(0, 0), (5, 9), (15, 15), (12, 3)] {
        assert_eq!(px(&gs, x, y) & 0xFFFF, (y << 8) | x, "pixel {x},{y}");
    }
}

#[test]
fn psmt8_texture_with_clut() {
    let mut gs = setup();
    let tbp = 0x2000u64;
    let cbp = 0x3000u64;
    let color = |e: u32| 0x8000_0000 | (e << 16) | ((255 - e) << 8) | e;
    // CLUT: 16x16 CT32, entry e stored at CSM1 position csm1_swap(e).
    let mut clut = Vec::new();
    for p in 0..256u32 {
        clut.extend_from_slice(&color(csm1_swap(p)).to_le_bytes());
    }
    upload(&mut gs, cbp, 1, 0, 16, 16, &clut);
    // Texture: 16x16 PSMT8, texel = x + 16*y (reversed bytes to exercise the index fully).
    let tex: Vec<u8> = (0..256u32).map(|i| (255 - i) as u8).collect();
    upload(&mut gs, tbp, 2, PSMT8 as u64, 16, 16, &tex);
    assert_eq!(read_pixel(&gs.vram, PSMT8, tbp as u32, 2, 3, 2), 255 - 35);
    let tex0 = tbp
        | (2 << 14)
        | ((PSMT8 as u64) << 20)
        | (4 << 26)
        | (4 << 30)
        | (1 << 34)
        | (1 << 35)
        | (cbp << 37)
        | (1u64 << 61);
    gs.gif_transfer(&ad(&[
        (TEX0_1, tex0),
        (PRIM, 6 | 0x10 | 0x100),
        (UV, 0),
        (XYZ2, xyz(0, 0, 0)),
        (UV, (16 << 4) | ((16 << 4) << 16)),
        (XYZ2, xyz(16, 16, 0)),
    ]));
    for (x, y) in [(0u32, 0u32), (9, 0), (3, 2), (15, 15), (8, 1)] {
        let idx = 255 - (x + 16 * y);
        assert_eq!(px(&gs, x, y), color(idx), "pixel {x},{y}");
    }
    // Entry 8 comes from the second row of the CLUT rectangle.
    assert_eq!(read_pixel(&gs.vram, PSMCT32, cbp as u32, 1, 0, 1), color(8));
}

#[test]
fn ct16_frame_and_dither_off() {
    let mut gs = setup();
    gs.gif_transfer(&ad(&[(FRAME_1, (10 << 16) | ((PSMCT16 as u64) << 24))]));
    sprite(&mut gs, 6, rgba(0xF8, 0x08, 0x80, 0x80), 0, 0, 4, 4, 0);
    let c = read_pixel(&gs.vram, PSMCT16, 0, 10, 2, 2);
    assert_eq!(c, 0x1F | (1 << 5) | (0x10 << 10) | 0x8000);
}

#[test]
fn reglist_mode() {
    let mut gs = setup();
    gs.gif_transfer(&ad(&[(PRIM, 6)]));
    let mut p = Pk::default();
    // NREG=3 (RGBAQ, XYZ2, XYZ2), NLOOP=1 -> 3 dwords, last qword's upper half is padding.
    p.tag(1, false, false, 0, 1, 3, 0x1 | (0x5 << 4) | (0x5 << 8));
    p.qw(rgba(7, 8, 9, 10), xyz(0, 0, 0));
    p.qw(xyz(4, 4, 0), 0xDEAD_BEEF);
    // Followed by a regular packet to check the state machine resynced.
    p.0.extend_from_slice(&ad(&[(RGBAQ, rgba(1, 1, 1, 1)), (XYZ2, xyz(10, 10, 0)), (XYZ2, xyz(12, 12, 0))]));
    gs.gif_transfer(&p.0);
    assert_eq!(px(&gs, 2, 2), 0x0A09_0807);
    assert_eq!(px(&gs, 11, 11), 0x0101_0101);
}

#[test]
fn packed_mode_with_pre_and_split_transfer() {
    let mut p = Pk::default();
    // PACKED, PRE=1 PRIM=sprite, NREG=3: RGBAQ, XYZ2, XYZ2; NLOOP=2.
    p.tag(2, true, true, 6, 0, 3, 0x1 | (0x5 << 4) | (0x5 << 8));
    for (c, x) in [(0x11u64, 0u32), (0x22, 20)] {
        p.qw(c | (c << 32), c | (0x80 << 32));
        p.qw((x << 4) as u64, 0);
        p.qw(((x + 4) << 4) as u64 | ((4u64 << 4) << 32), 0);
    }
    let full = p.0.clone();
    let mut a = setup();
    a.gif_transfer(&full);
    let mut b = setup();
    b.gif_transfer(&full[..48]);
    b.gif_transfer(&full[48..80]);
    b.gif_transfer(&full[80..]);
    assert_eq!(px(&a, 1, 1), 0x8011_1111);
    assert_eq!(px(&a, 21, 1), 0x8022_2222);
    assert_eq!(a.vram, b.vram);
}

#[test]
fn packed_xyz2_adc_does_not_kick() {
    let mut gs = setup();
    let mut p = Pk::default();
    p.tag(1, true, true, 6, 0, 3, 0x1 | (0x5 << 4) | (0x5 << 8));
    p.qw(0x55 | (0x55 << 32), 0x55 | (0x80 << 32));
    p.qw(0, 0);
    p.qw((4 << 4) | ((4u64 << 4) << 32), 1 << 47);
    gs.gif_transfer(&p.0);
    assert_eq!(px(&gs, 1, 1), 0);
}

#[test]
fn csr_finish_and_imr() {
    let mut gs = Gs::new();
    let csr = gs.read_priv(0x1200_1000) as u32;
    assert_eq!(csr >> 24, 0x55);
    assert_eq!((csr >> 16) & 0xFF, 0x1B);
    // Masked by default.
    gs.gif_transfer(&ad(&[(FINISH, 0)]));
    assert_eq!(gs.read_priv(0x1200_1000) & 2, 2);
    assert!(!gs.take_irq());
    // Clear (write 1) and unmask FINISH.
    gs.write_priv(0x1200_1000, 2);
    assert_eq!(gs.read_priv(0x1200_1000) & 2, 0);
    gs.write_priv(0x1200_1010, 0x7F00 & !(1 << 9));
    assert!(!gs.take_irq());
    gs.gif_transfer(&ad(&[(FINISH, 0)]));
    assert!(gs.take_irq());
    assert!(!gs.take_irq());
    // Still set -> no new edge.
    gs.gif_transfer(&ad(&[(FINISH, 0)]));
    assert!(!gs.take_irq());
    // 32-bit CSR write clears it.
    gs.write_priv32(0x1200_1000, 2);
    assert_eq!(gs.read_priv(0x1200_1000) & 2, 0);

    // VSINT + FIELD toggle.
    let f0 = gs.read_priv(0x1200_1000) & (1 << 13);
    gs.write_priv(0x1200_1010, 0x7F00 & !(1 << 11));
    gs.on_vblank(true);
    assert!(gs.take_irq());
    assert_eq!(gs.read_priv(0x1200_1000) & 8, 8);
    assert_ne!(gs.read_priv(0x1200_1000) & (1 << 13), f0);

    // SIGNAL updates SIGLBLID.
    gs.gif_transfer(&ad(&[(0x60, 0x1234 | (0xFFFF_FFFFu64 << 32))]));
    assert_eq!(gs.read_priv(0x1200_1080) & 0xFFFF_FFFF, 0x1234);
    assert_eq!(gs.read_priv(0x1200_1000) & 1, 1);
}

#[test]
fn local_to_local_copy() {
    let mut gs = setup();
    sprite(&mut gs, 6, rgba(5, 6, 7, 8), 0, 0, 8, 8, 0);
    gs.gif_transfer(&ad(&[
        (BITBLTBUF, (10 << 16) | (10u64 << 48)),
        (TRXPOS, (100u64 << 32) | (50u64 << 48)),
        (TRXREG, 8 | (8u64 << 32)),
        (TRXDIR, 2),
    ]));
    assert_eq!(px(&gs, 100, 50), 0x0807_0605);
    assert_eq!(px(&gs, 107, 57), 0x0807_0605);
    assert_eq!(px(&gs, 108, 57), 0);
}

#[test]
fn ct24_upload() {
    let mut gs = Gs::new();
    let data: Vec<u8> = (0..48u8).collect(); // 16 pixels of 3 bytes
    upload(&mut gs, 0, 1, PSMCT24 as u64, 4, 4, &data);
    assert_eq!(read_pixel(&gs.vram, PSMCT24, 0, 1, 0, 0), 0x020100);
    assert_eq!(read_pixel(&gs.vram, PSMCT24, 0, 1, 2, 1), 0x141312);
    assert_eq!(read_pixel(&gs.vram, PSMCT24, 0, 1, 3, 3), 0x2F2E2D);
}

#[test]
fn gif_paths_keep_separate_packet_state() {
    // A PATH2 A+D packet is split in two; a complete PATH3 packet arrives in between.
    let mut g = Gs::new();
    let p2 = ad(&[(FRAME_1, 0x11), (XYOFFSET_1, 0x22)]);
    g.gif_transfer_path(2, &p2[..32]); // tag + first A+D
    g.gif_transfer_path(3, &ad(&[(TEST_1, 0x33)]));
    g.gif_transfer_path(2, &p2[32..]);
    assert_eq!(g.ctx[0].frame, 0x11);
    assert_eq!(g.ctx[0].test, 0x33);
    assert_eq!(g.ctx[0].xyoffset, 0x22);
    assert_eq!(g.scanmsk, 0);
}

#[test]
fn path1_kick_starts_at_a_giftag() {
    // An XGKICK whose data ends inside a packet (no EOP within VU1 memory) must not leave
    // PATH1 mid-packet: the next kick begins with its own GIFtag.
    let mut g = Gs::new();
    let mut p = Pk::default();
    p.tag(8, false, false, 0, 0, 1, 0x1); // 8 RGBAQ qwords announced, only 1 follows
    p.qw(rgba(1, 2, 3, 4), 0);
    g.gif_transfer_path(1, &p.0);
    // Second kick: a complete A+D packet (read as leftover RGBAQ data it would be lost).
    let mut q = Pk::default();
    q.tag(1, true, false, 0, 0, 1, 0xE);
    q.qw(0x33, TEST_1 as u64);
    g.gif_transfer_path(1, &q.0);
    assert_eq!(g.ctx[0].test, 0x33);
    assert_eq!(g.scanmsk, 0);
    // The packet state of the other paths is unaffected by a kick.
    let p2 = ad(&[(FRAME_1, 0x44), (XYOFFSET_1, 0x55)]);
    g.gif_transfer_path(2, &p2[..32]);
    g.gif_transfer_path(1, &ad(&[(TEST_1, 0x66)]));
    g.gif_transfer_path(2, &p2[32..]);
    assert_eq!((g.ctx[0].frame, g.ctx[0].xyoffset, g.ctx[0].test), (0x44, 0x55, 0x66));
}

/// Draws three distinct framebuffer lines (0, 1 and 255) and shows circuit 2 with a
/// 512-line DISPLAY2 rectangle. SMODE2 is left to the caller.
fn display_lines_fixture() -> Gs {
    let mut gs = setup();
    sprite(&mut gs, 6, rgba(0x10, 0x20, 0x30, 0x80), 0, 0, 640, 1, 0);
    sprite(&mut gs, 6, rgba(0x40, 0x50, 0x60, 0x80), 0, 1, 640, 2, 0);
    sprite(&mut gs, 6, rgba(0x70, 0x80, 0x90, 0x80), 0, 255, 640, 256, 0);
    gs.write_priv(0x1200_0000, 2); // PMODE: EN2 only
    gs.write_priv(0x1200_0090, 10 << 9); // DISPFB2: FBW=10, CT32, base 0
    gs.write_priv(0x1200_00A0, (2559u64 << 32) | (511u64 << 44)); // DISPLAY2: DW=2559, DH+1=512
    gs
}

fn out_px(out: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * w + x) * 4) as usize;
    out[i..i + 4].try_into().unwrap()
}

#[test]
fn interlaced_frame_mode_doubles_lines() {
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 3); // SMODE2: INT | FFMD
    // A first field (no previous one to weave with) is line-doubled at its own position:
    // even field (FIELD 0 scanned out, toggled at this vblank) on rows 2y, 2y + 1.
    let (w, h, out) = show_field(&mut gs);
    assert_eq!((w, h), (640, 512));
    let a = [0x10, 0x20, 0x30, 0xFF];
    let b = [0x40, 0x50, 0x60, 0xFF];
    let c = [0x70, 0x80, 0x90, 0xFF];
    let black = [0, 0, 0, 0xFF];
    for x in [0, 639] {
        assert_eq!(out_px(&out, w, x, 0), a);
        assert_eq!(out_px(&out, w, x, 1), a);
        assert_eq!(out_px(&out, w, x, 2), b);
        assert_eq!(out_px(&out, w, x, 3), b);
        assert_eq!(out_px(&out, w, x, 4), black);
        assert_eq!(out_px(&out, w, x, 510), c);
        assert_eq!(out_px(&out, w, x, 511), c);
    }
    // Odd first field: line y on rows 2y + 1 and 2y + 2 (row 0 repeats line 0).
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 0); // progressive first (even field), so no field is stored
    show_field(&mut gs);
    gs.write_priv(0x1200_0020, 3);
    let (w, _, out) = show_field(&mut gs);
    let col: Vec<[u8; 4]> = (0..6).map(|y| out_px(&out, w, 0, y)).collect();
    assert_eq!(col, [a, a, a, b, b, black]);
    assert_eq!([out_px(&out, w, 0, 510), out_px(&out, w, 0, 511)], [black, c]);
}

#[test]
fn interlaced_field_mode_is_not_doubled() {
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 1); // SMODE2: INT only (field mode)
    let mut out = Vec::new();
    let (w, h) = gs.render_display(&mut out);
    assert_eq!((w, h), (640, 512));
    let a = [0x10, 0x20, 0x30, 0xFF];
    let b = [0x40, 0x50, 0x60, 0xFF];
    let c = [0x70, 0x80, 0x90, 0xFF];
    let black = [0, 0, 0, 0xFF];
    assert_eq!(out_px(&out, w, 0, 0), a);
    assert_eq!(out_px(&out, w, 0, 1), b);
    assert_eq!(out_px(&out, w, 0, 2), black);
    assert_eq!(out_px(&out, w, 0, 255), c);
    assert_eq!(out_px(&out, w, 0, 256), black);
}

/// One displayed field: vertical blank start (FIELD toggles), then the picture.
fn show_field(gs: &mut Gs) -> (u32, u32, Vec<u8>) {
    gs.on_vblank(true);
    let mut out = Vec::new();
    let (w, h) = gs.render_display(&mut out);
    (w, h, out)
}

/// FRAME-read interlace: each field renders a 256-line picture; the output weaves the field
/// just scanned out with the previous one (parity from CSR.FIELD before the toggle).
#[test]
fn interlaced_frame_mode_weaves_fields() {
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 3); // SMODE2: INT | FFMD
    let a = [0x10, 0x20, 0x30, 0xFF];
    let b = [0x40, 0x50, 0x60, 0xFF];
    let c = [0x70, 0x80, 0x90, 0xFF];
    let d = [0x11, 0x22, 0x33, 0xFF];
    let e = [0x44, 0x55, 0x66, 0xFF];
    // First field (FIELD 0 -> 1 at this vblank: field 0 was shown): no previous field yet,
    // so every line is doubled.
    let field0 = gs.read_priv(0x1200_1000) >> 13 & 1;
    assert_eq!(field0, 0);
    let (w, h, out) = show_field(&mut gs);
    assert_eq!((w, h), (640, 512));
    assert_eq!([out_px(&out, w, 5, 0), out_px(&out, w, 5, 1), out_px(&out, w, 5, 2)], [a, a, b]);
    // Second field (odd): new content in lines 0 / 1; it fills the odd output rows. The even
    // rows show the first field where it lies between this field's neighbouring lines (row 2:
    // b between d and e), else the nearest bound (row 0, above the picture: only d).
    sprite(&mut gs, 6, rgba(0x11, 0x22, 0x33, 0x80), 0, 0, 640, 1, 0);
    sprite(&mut gs, 6, rgba(0x44, 0x55, 0x66, 0x80), 0, 1, 640, 2, 0);
    let (w, _, out) = show_field(&mut gs);
    let col: Vec<[u8; 4]> = (0..4).map(|y| out_px(&out, w, 5, y)).collect();
    assert_eq!(col, [d, d, b, e]);
    assert_eq!([out_px(&out, w, 5, 510), out_px(&out, w, 5, 511)], [c, c]);
    // Third field (even again): even rows show the current lines. Row 1: the second field's
    // d is outside [e, c] (motion), clamped per channel to e; row 3: e lies in [black, e].
    sprite(&mut gs, 6, rgba(0x70, 0x80, 0x90, 0x80), 0, 0, 640, 1, 0);
    let (w, _, out) = show_field(&mut gs);
    let col: Vec<[u8; 4]> = (0..4).map(|y| out_px(&out, w, 5, y)).collect();
    assert_eq!(col, [c, e, e, e]);
    // A geometry change (here: progressive) drops the stored field.
    gs.write_priv(0x1200_0020, 0);
    show_field(&mut gs);
    gs.write_priv(0x1200_0020, 3);
    let (w, _, out) = show_field(&mut gs);
    assert_eq!([out_px(&out, w, 5, 0), out_px(&out, w, 5, 1)], [c, c]);
}

/// Two read circuits blended with a fixed alpha, circuit 2 reading the same buffer one line
/// lower (DISPFB2.DBY = 1, as GTA III's loading screens do for a flicker filter).
#[test]
fn two_circuits_fixed_alpha_with_dby_offset() {
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 1); // SMODE2: INT, FIELD read
    // PMODE: EN1 | EN2 | MMOD, ALP = 0x80.
    gs.write_priv(0x1200_0000, 3 | 1 << 5 | 0x80 << 8);
    gs.write_priv(0x1200_0070, 10 << 9); // DISPFB1
    gs.write_priv(0x1200_0090, 10 << 9 | 1u64 << 43); // DISPFB2: DBY = 1
    let disp = |dy: u64, dh: u64| 2559u64 << 32 | dh << 44 | 3 << 23 | dy << 12 | 0x27C;
    gs.write_priv(0x1200_0080, disp(50, 447)); // DISPLAY1
    gs.write_priv(0x1200_00A0, disp(50, 446)); // DISPLAY2
    let (w, h, out) = show_field(&mut gs);
    assert_eq!((w, h), (640, 448));
    let mix = |s: [u8; 3], d: [u8; 3]| -> [u8; 4] {
        let m = |s: u8, d: u8| ((s as u32 * 0x80 + d as u32 * (255 - 0x80)) / 255) as u8;
        [m(s[0], d[0]), m(s[1], d[1]), m(s[2], d[2]), 0xFF]
    };
    let (a, b, c, k) = ([0x10, 0x20, 0x30], [0x40, 0x50, 0x60], [0x70, 0x80, 0x90], [0, 0, 0]);
    assert_eq!(out_px(&out, w, 9, 0), mix(a, b)); // line 0 over line 1
    assert_eq!(out_px(&out, w, 9, 1), mix(b, k)); // line 1 over line 2
    assert_eq!(out_px(&out, w, 9, 254), mix(k, c)); // line 254 over line 255
    assert_eq!(out_px(&out, w, 9, 255), mix(c, k));
}

/// DISPLAYn.DY: a circuit starting lower on the screen is shifted down against the other.
#[test]
fn two_circuits_dy_offset_shifts_circuit() {
    let mut gs = display_lines_fixture();
    gs.write_priv(0x1200_0020, 0); // progressive
    gs.write_priv(0x1200_0000, 3 | 1 << 5 | 0xFF << 8); // EN1 | EN2 | MMOD, ALP = 1.0
    gs.write_priv(0x1200_0070, 10 << 9);
    let disp = |dy: u64| 2559u64 << 32 | 255 << 44 | 3 << 23 | dy << 12;
    gs.write_priv(0x1200_0080, disp(27)); // circuit 1 starts 2 lines below circuit 2
    gs.write_priv(0x1200_00A0, disp(25));
    gs.write_priv(0x1200_00E0, 0x0A0B0C); // BGCOLOR
    let (w, h, out) = show_field(&mut gs);
    assert_eq!((w, h), (640, 256));
    // Rows 0 / 1: circuit 1 not yet started, circuit 2 (lines 0, 1) shows through.
    assert_eq!(out_px(&out, w, 3, 0), [0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(out_px(&out, w, 3, 1), [0x40, 0x50, 0x60, 0xFF]);
    // Row 2: circuit 1 line 0 (alpha 1.0).
    assert_eq!(out_px(&out, w, 3, 2), [0x10, 0x20, 0x30, 0xFF]);
    assert_eq!(out_px(&out, w, 3, 3), [0x40, 0x50, 0x60, 0xFF]);
    assert_eq!(out_px(&out, w, 3, 4), [0, 0, 0, 0xFF]);
}

// ---- fast pipeline vs generic pipeline ----------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn row_addr_matches_addr() {
    let mut r = Rng(0x1234_5678_9abc_def1);
    for psm in [PSMCT32, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMZ32, PSMZ16, PSMZ16S] {
        let s = swizzle(psm);
        for _ in 0..2000 {
            let bp = r.below(0x4000) as u32;
            let bw = r.below(64) as u32;
            let y = r.below(4096) as u32;
            let x = r.below(4096) as u32;
            assert_eq!(s.row(bp, bw, y).at(x), s.addr(bp, bw, x, y), "psm {psm:#x}");
        }
    }
}

/// Random drawing state + random primitives drawn by both pipelines must give identical VRAM.
#[test]
fn fast_pipeline_matches_generic() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    // Shared texture / CLUT content.
    let mut tex32 = Vec::new();
    for _ in 0..64 * 64 {
        tex32.extend_from_slice(&(r.next() as u32).to_le_bytes());
    }
    let tex8: Vec<u8> = (0..64 * 64).map(|_| r.next() as u8).collect();
    let mut clut = Vec::new();
    for _ in 0..256 {
        clut.extend_from_slice(&(r.next() as u32).to_le_bytes());
    }
    let mut a = setup();
    let mut b = setup();
    b.generic_only = true;
    for g in [&mut a, &mut b] {
        upload(g, 0x2000, 1, 0, 64, 64, &tex32);
        upload(g, 0x2400, 1, PSMT8 as u64, 64, 64, &tex8);
        upload(g, 0x2800, 1, 0, 16, 16, &clut);
        upload(g, 0x2C00, 1, PSMCT16 as u64, 64, 64, &tex8[..]);
        upload(g, 0x2C00, 1, PSMCT16 as u64, 64, 32, &tex32[..64 * 32 * 2]);
        upload(g, 0x3000, 1, PSMT4 as u64, 64, 64, &tex8[..64 * 32]);
    }
    for round in 0..600 {
        let mut regs: Vec<(u8, u64)> = Vec::new();
        let zpsm = [0u64, 1, 2, 10][r.below(4) as usize];
        regs.push((ZBUF_1, 300 | (zpsm << 24) | ((r.below(2)) << 32)));
        // ZTE with ZTST in 1..=3 (NEVER and the generic-only features are covered elsewhere).
        let test = if r.below(3) == 0 { 0 } else { (1 << 16) | ((1 + r.below(3)) << 17) };
        let test = test | if r.below(4) == 0 { 1 | (1 << 1) } else { 0 }; // ATE with ALWAYS
        regs.push((TEST_1, test));
        regs.push((ALPHA_1, r.below(256) | (r.below(256) << 32)));
        regs.push((0x49, r.below(2))); // PABE
        regs.push((0x46, r.below(2))); // COLCLAMP
        regs.push((0x4A, r.below(2))); // FBA_1
        let tw = 4 + r.below(3);
        let th = 4 + r.below(3);
        let tex0 = match r.below(5) {
            0 => 0x2400 | ((PSMT8 as u64) << 20) | (0x2800 << 37) | (1u64 << 61),
            1 => 0x2C00 | ((PSMCT16 as u64) << 20),
            2 => 0x3000 | ((PSMT4 as u64) << 20) | (0x2800 << 37) | (1u64 << 61),
            3 => 0x2000 | ((PSMCT24 as u64) << 20),
            _ => 0x2000,
        }
            | (1 << 14)
            | (tw << 26)
            | (th << 30)
            | (r.below(2) << 34)
            | (r.below(4) << 35);
        regs.push((TEX0_1, tex0));
        regs.push((0x14, r.below(2) << 5 | (r.below(2) << 6))); // TEX1_1: MMAG / MMIN
        let wm = r.below(3);
        regs.push((0x08, wm | (wm << 2) | (3 << 4) | (40 << 14) | (5 << 24) | (50u64 << 34))); // CLAMP_1
        let tri = r.below(2) == 0;
        let prim = if tri { 3 } else { 6 } | (r.below(2) << 3) | (r.below(2) << 4) | (r.below(2) << 6) | (r.below(2) << 8);
        regs.push((PRIM, prim));
        let n = if tri { 3 } else { 2 };
        for _ in 0..n {
            regs.push((RGBAQ, rgba(r.next() as u8, r.next() as u8, r.next() as u8, r.next() as u8)));
            let s = (r.below(2000) as f32 - 500.0) / 1000.0;
            let t = (r.below(2000) as f32 - 500.0) / 1000.0;
            regs.push((0x02, s.to_bits() as u64 | (t.to_bits() as u64) << 32));
            // Often the neutral MODULATE colour 0x80 (with a random alpha).
            let c = if r.below(3) == 0 {
                rgba(0x80, 0x80, 0x80, if r.below(2) == 0 { 0x80 } else { r.next() as u8 })
            } else {
                rgba(r.next() as u8, r.next() as u8, r.next() as u8, r.next() as u8)
            };
            regs.push((RGBAQ, c & 0xFFFF_FFFF | (((0.5 + r.below(1000) as f32 / 500.0).to_bits() as u64) << 32)));
            regs.push((UV, r.below(0x1400) | (r.below(0x1400) << 16)));
            let x = r.below(150 * 16) as u64;
            let y = r.below(150 * 16) as u64;
            regs.push((XYZ2, x | (y << 16) | ((r.next() & 0xFFFF_FFFF) << 32)));
        }
        let pk = ad(&regs);
        a.gif_transfer(&pk);
        b.gif_transfer(&pk);
        if a.vram != b.vram {
            let i = a.vram.iter().zip(b.vram.iter()).position(|(x, y)| x != y).unwrap();
            panic!("round {round}: vram differs at word {i:#x}: fast {:08x} generic {:08x}", a.vram[i], b.vram[i]);
        }
    }
}
#[test]
fn ffloor_matches_floor() {
    let mut r = Rng(77);
    let special = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2147483647.0, 2147483647.5, 2147483648.0, -2147483648.0,
        -2147483648.5, -2147483649.0, 1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1e-300];
    for &v in special.iter() {
        assert_eq!(super::draw::ffloor(v), v.floor() as i32, "{v}");
    }
    for _ in 0..100000 {
        let v = f64::from_bits(r.next());
        assert_eq!(super::draw::ffloor(v), v.floor() as i32, "{v}");
        let v = (r.next() as i64 as f64) / (1u64 << (r.below(40))) as f64;
        assert_eq!(super::draw::ffloor(v), v.floor() as i32, "{v}");
    }
}

/// Sprites whose u steps are exact in fixed point (1:1, 2:1, 1:2 copies at texel centres and
/// edges, negative offsets) must match the generic pipeline, for every wrap mode and filter.
#[test]
fn fast_sprite_fixed_point_u_matches_generic() {
    let mut r = Rng(42);
    let mut tex32 = Vec::new();
    for _ in 0..64 * 64 {
        tex32.extend_from_slice(&(r.next() as u32).to_le_bytes());
    }
    let mut a = setup();
    let mut b = setup();
    b.generic_only = true;
    for g in [&mut a, &mut b] {
        upload(g, 0x2000, 1, 0, 64, 64, &tex32);
    }
    let mut n = 0;
    for psm in [0u64, 1] {
        for wm in 0..3u64 {
            for filt in 0..2u64 {
                for &(u0, u1, w) in &[(8u64, 8 + 64 * 16, 64u32), (0, 128 * 16, 64), (8, 8 + 32 * 16, 64), (24, 24 + 64 * 16, 128), (0x3000, 0x3000 + 16 * 16, 16)] {
                    let tex0 = 0x2000 | (1 << 14) | (psm << 20) | (6 << 26) | (6 << 30) | (1 << 35);
                    let regs = [
                        (TEX0_1, tex0),
                        (0x14, filt << 5),
                        (0x08, wm | (wm << 2) | (3 << 4) | (40 << 14) | (5 << 24) | (50u64 << 34)),
                        (PRIM, 6 | 0x10 | 0x100),
                        (UV, u0 | (u0 << 16)),
                        (XYZ2, xyz(3, 5 + n, 0)),
                        (UV, u1 | (u1 << 16)),
                        (XYZ2, xyz(3 + w, 5 + n + 40, 0)),
                    ];
                    let pk = ad(&regs);
                    a.gif_transfer(&pk);
                    b.gif_transfer(&pk);
                    assert!(a.vram == b.vram, "psm {psm} wm {wm} filt {filt} u {u0}..{u1} w {w}");
                    n = (n + 7) % 300;
                }
            }
        }
    }
    assert_ne!(px(&a, 10, 10), 0);
}

/// A magnifying sprite that samples the framebuffer it draws into (feedback) must see its own
/// earlier writes like the generic pipeline does.
#[test]
fn fast_sprite_feedback_matches_generic() {
    let mut a = setup();
    let mut b = setup();
    b.generic_only = true;
    let mut r = Rng(5);
    for g in [&mut a, &mut b] {
        // Some content in the top-left of the frame.
        for i in 0..40 {
            sprite(g, 6, rgba(i * 6, 255 - i * 6, i, 0x80), i as u32 * 3, i as u32 * 2, 200 - i as u32, 150 - i as u32, 0);
        }
    }
    let _ = r.next();
    // v maps pixel row y to texel row y (the row being drawn), u magnifies 2x: later pixels
    // of a row read texels written by earlier pixels of the same row.
    for (filt, v0) in [(0u64, 160u64), (1, 168), (1, 160), (0, 24)] {
        // TEX0 = the frame itself (TBP 0, TBW 10, CT32, 1024x512), DECAL.
        let tex0 = (10 << 14) | (10 << 26) | (9 << 30) | (1 << 34) | (1 << 35);
        let pk = ad(&[
            (TEX0_1, tex0),
            (0x14, filt << 5),
            (0x08, 1 | (1 << 2)),
            (PRIM, 6 | 0x10 | 0x100),
            (UV, (v0 << 16) | 8),
            (XYZ2, xyz(10, 10, 0)),
            (UV, ((v0 + 220 * 16) << 16) | (8 + 90 * 16)),
            (XYZ2, xyz(190, 230, 0)),
        ]);
        a.gif_transfer(&pk);
        b.gif_transfer(&pk);
        assert!(a.vram == b.vram, "filter {filt} v0 {v0}");
    }
    // One row (y = 31, the last row of the first page row), bilinear between texel rows 31 and
    // 32 and between each pixel and its left neighbour: the overlap check must include texel
    // row 31 (the second tap row 32 is in the next page row).
    let tex0 = (10 << 14) | (10 << 26) | (9 << 30) | (1 << 34) | (1 << 35);
    let pk = ad(&[
        (TEX0_1, tex0),
        (0x14, 1 << 5),
        (0x08, 1 | (1 << 2)),
        (PRIM, 6 | 0x10 | 0x100),
        (UV, ((32 * 16) << 16) | 16),
        (XYZ2, xyz(1, 31, 0)),
        (UV, ((33 * 16) << 16) | (16 + 60 * 16)),
        (XYZ2, xyz(61, 32, 0)),
    ]);
    a.gif_transfer(&pk);
    b.gif_transfer(&pk);
    assert!(a.vram == b.vram, "row 31 smear");
    // Rows 40.. sampling texel rows 40 above (bilinear, 1:1 and 2x): every page read at row r
    // was last written before r (the row-ordered check allows the span pipeline).
    for (filt, du) in [(1u64, 16u64), (0, 8), (1, 8)] {
        let pk = ad(&[
            (TEX0_1, tex0),
            (0x14, filt << 5),
            (0x08, 1 | (1 << 2)),
            (PRIM, 6 | 0x10 | 0x100),
            (UV, (8u64 << 16) | 8),
            (XYZ2, xyz(0, 40, 0)),
            (UV, ((8 + 190 * 16) << 16) | (8 + 200 * du)),
            (XYZ2, xyz(200, 230, 0)),
        ]);
        a.gif_transfer(&pk);
        b.gif_transfer(&pk);
        assert!(a.vram == b.vram, "lagging rows filter {filt} du {du}");
    }
}

/// Triangle drawn with UV texel coordinates covering the top-left 32x32 pixels with texels
/// 0..32 (point sampled, DECAL), texture `tex0`, context 1.
fn tex_tri(g: &mut Gs, tex0: u64) {
    let uvp = |u: u64, v: u64| (u * 16 + 8) | ((v * 16 + 8) << 16);
    g.gif_transfer(&ad(&[
        (TEX0_1, tex0),
        (0x14, 0),
        (0x08, 0),
        (PRIM, 4 | 0x10 | 0x100),
        (UV, uvp(0, 0)),
        (XYZ2, xyz(0, 0, 0)),
        (UV, uvp(32, 0)),
        (XYZ2, xyz(32, 0, 0)),
        (UV, uvp(0, 32)),
        (XYZ2, xyz(0, 32, 0)),
        (UV, uvp(32, 32)),
        (XYZ2, xyz(32, 32, 0)),
    ]));
}

/// The decoded-texture cache must notice every way the texture can change: image transfers
/// into the texture or the CLUT, TEX0 / TEXA changes, local->local copies and rendering into the
/// texture. Fast (cached) and generic pipelines are compared after each step, plus explicit
/// texel checks.
#[test]
fn texture_cache_invalidation() {
    let mut a = setup();
    let mut b = setup();
    b.generic_only = true;
    let t16 = 0x2C00u64;
    let t8 = 0x3000u64;
    let cbp = 0x3400u64;
    let tex16 = |tbp: u64| tbp | (1 << 14) | ((PSMCT16 as u64) << 20) | (6 << 26) | (6 << 30) | (1 << 34) | (1 << 35);
    let tex8 = |cld: u64| t8 | (1 << 14) | ((PSMT8 as u64) << 20) | (6 << 26) | (6 << 30) | (1 << 34) | (1 << 35) | (cbp << 37) | (cld << 61);
    let steps: Vec<Box<dyn Fn(&mut Gs)>> = vec![
        Box::new(|g| {
            let d: Vec<u8> = (0..64 * 64 * 2).map(|i| (i * 7 + 3) as u8).collect();
            upload(g, t16, 1, PSMCT16 as u64, 64, 64, &d);
            let d: Vec<u8> = (0..64 * 64).map(|i| (i % 251) as u8).collect();
            upload(g, t8, 1, PSMT8 as u64, 64, 64, &d);
            let mut c = Vec::new();
            for i in 0..256u32 {
                c.extend_from_slice(&(0x8000_0000 | i * 0x10101).to_le_bytes());
            }
            upload(g, cbp, 1, 0, 16, 16, &c);
            tex_tri(g, tex16(t16));
        }),
        // Same texture again (cache hit).
        Box::new(|g| tex_tri(g, tex16(t16))),
        // New texture data by image transfer (rows 4..12).
        Box::new(|g| {
            let d: Vec<u8> = (0..64 * 8 * 2).map(|i| (i * 13 + 1) as u8).collect();
            g.gif_transfer(&ad(&[
                (BITBLTBUF, (t16 << 32) | (1 << 48) | ((PSMCT16 as u64) << 56)),
                (TRXPOS, 4u64 << 48),
                (TRXREG, 64 | (8u64 << 32)),
                (TRXDIR, 0),
            ]));
            let mut p = Pk::default();
            p.tag((d.len() / 16) as u64, true, false, 0, 2, 0, 0);
            p.0.extend_from_slice(&d);
            g.gif_transfer(&p.0);
            tex_tri(g, tex16(t16));
        }),
        // TEXA changes the alpha expansion of CT16 texels.
        Box::new(|g| {
            g.gif_transfer(&ad(&[(0x3B, 0x30 | (0x70u64 << 32) | (1 << 15))]));
            tex_tri(g, tex16(t16));
        }),
        // Render into the texture (frame = texture memory, CT16), then sample it.
        Box::new(|g| {
            g.gif_transfer(&ad(&[(FRAME_1, (t16 >> 5) | (1 << 16) | ((PSMCT16 as u64) << 24))]));
            sprite(g, 6, rgba(0xF0, 0x10, 0x80, 0x80), 8, 8, 20, 30, 0);
            g.gif_transfer(&ad(&[(FRAME_1, 10 << 16)]));
            tex_tri(g, tex16(t16));
        }),
        // Local->local copy into the texture.
        Box::new(|g| {
            g.gif_transfer(&ad(&[
                (BITBLTBUF, (10 << 16) | (t16 << 32) | (1 << 48) | ((PSMCT16 as u64) << 56)),
                (TRXPOS, 16 | (16 << 16) | (6u64 << 32) | (3u64 << 48)),
                (TRXREG, 16 | (16u64 << 32)),
                (TRXDIR, 2),
            ]));
            tex_tri(g, tex16(t16));
        }),
        // Indexed texture with CLUT load.
        Box::new(|g| tex_tri(g, tex8(1))),
        Box::new(|g| tex_tri(g, tex8(0))),
        // New CLUT contents by image transfer + reload (CLD=1).
        Box::new(|g| {
            let mut c = Vec::new();
            for i in 0..256u32 {
                c.extend_from_slice(&(0x8000_0000 | (255 - i) << 8).to_le_bytes());
            }
            upload(g, cbp, 1, 0, 16, 16, &c);
            tex_tri(g, tex8(1));
        }),
        // TEX0 rewrite to another texture address.
        Box::new(|g| tex_tri(g, tex16(t16 + 0x20))),
        // Scissor change is honoured.
        Box::new(|g| {
            g.gif_transfer(&ad(&[(SCISSOR_1, scissor(4, 4, 11, 13))]));
            sprite(g, 6, rgba(0, 0, 0, 0), 0, 0, 64, 64, 0);
            tex_tri(g, tex16(t16));
            g.gif_transfer(&ad(&[(SCISSOR_1, scissor(0, 0, 639, 447))]));
        }),
    ];
    for (i, step) in steps.iter().enumerate() {
        let before = (px(&a, 3, 5), px(&a, 12, 14));
        step(&mut a);
        step(&mut b);
        assert!(a.vram == b.vram, "step {i}: fast and generic differ");
        match i {
            // After the CLUT change the palette entry of texel (1, 0) must be the new one.
            8 => {
                let idx = read_pixel(&a.vram, PSMT8, t8 as u32, 1, 1, 0);
                let e = csm1_swap(idx);
                assert_eq!(px(&a, 1, 0), 0x8000_0000 | (255 - e) << 8);
            }
            // Scissor: outside unchanged black from the clear, inside drawn.
            10 => {
                assert_eq!((px(&a, 3, 5), px(&a, 12, 14)), before);
                assert_ne!(px(&a, 5, 5), 0);
            }
            _ => {}
        }
    }
    // The cache was actually used.
    assert!(!a.texcache.entries.is_empty());
}

#[test]
fn separable_addressing_matches_addr() {
    assert!(swizzle(PSMCT32).sep().is_some());
    assert!(swizzle(PSMZ32).sep().is_some());
    let mut r = Rng(99);
    for psm in [PSMCT32, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMZ32, PSMZ16, PSMZ16S] {
        let s = swizzle(psm);
        let Some(sp) = s.sep() else { continue };
        for _ in 0..5000 {
            let bp = r.below(0x4000) as u32;
            let bw = r.below(64) as u32;
            let (x, y) = (r.below(4096) as u32, r.below(4096) as u32);
            assert_eq!(sp.y_part(bp, bw, y).wrapping_add(sp.x_part(x)) & sp.mask(), s.addr(bp, bw, x, y), "psm {psm:#x}");
        }
    }
}

/// Gouraud triangles where only some channels vary along x (the others are constant per row)
/// must match the generic pipeline, untextured and modulating a texture.
#[test]
fn gouraud_partial_gradients_match_generic() {
    let mut a = setup();
    let mut b = setup();
    b.generic_only = true;
    let tex: Vec<u8> = (0..32 * 32 * 4).map(|i| (i * 37 + 11) as u8).collect();
    for g in [&mut a, &mut b] {
        upload(g, 0x3000, 1, 0, 32, 32, &tex);
    }
    let tex0 = 0x3000u64 | (1 << 14) | (5 << 26) | (5 << 30) | (1 << 34);
    let cases = [
        (0x80, 0x80, 0x80, [0x10u8, 0x90, 0xF0]),
        (0x20, 0x40, 0x60, [0x80, 0x80, 0x80]),
    ];
    for (k, &(r, g_, bl, alphas)) in cases.iter().enumerate() {
        for tme in [0u64, 0x10] {
            let mut regs = vec![(TEX0_1, tex0), (PRIM, 3 | 0x08 | tme | 0x100)];
            let vs = [(2u32, 2u32), (120, 10), (30, 90)];
            for (i, &(x, y)) in vs.iter().enumerate() {
                let (rr, gg) = if k == 1 { (r + i as u8 * 50, g_) } else { (r, g_) };
                regs.push((RGBAQ, rgba(rr, gg, bl, alphas[i])));
                regs.push((UV, ((y * 8) << 16 | x * 8) as u64));
                regs.push((XYZ2, xyz(x, y, 0)));
            }
            let pk = ad(&regs);
            a.gif_transfer(&pk);
            b.gif_transfer(&pk);
            assert!(a.vram == b.vram, "case {k} tme {tme}");
        }
    }
}

#[test]
fn floor_div_matches_div_euclid() {
    let mut r = Rng(17);
    for i in 0..200_000u64 {
        let a = match i % 3 {
            0 => r.next() as i64,
            1 => (r.next() as i64) >> (r.below(60) as u32),
            _ => r.below(1 << 20) as i64 - (1 << 19),
        };
        let sh = 1 + r.below(40);
        let b = (r.below(1 << sh) as i64).max(1);
        assert_eq!(super::draw::floor_div(a, b), a.div_euclid(b), "{a} / {b}");
        assert_eq!(super::draw::ceil_div(a, b), -((-a).div_euclid(b)), "{a} / {b}");
    }
}

// ---- local->host transfers ------------------------------------------------------------------

fn lcg_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (s >> 16) as u8
        })
        .collect()
}

fn download(gs: &mut Gs, sbp: u64, sbw: u64, spsm: u64, x: u64, y: u64, w: u64, h: u64) {
    gs.gif_transfer(&ad(&[
        (BITBLTBUF, sbp | (sbw << 16) | (spsm << 24)),
        (TRXPOS, x | (y << 16)),
        (TRXREG, w | (h << 32)),
        (TRXDIR, 1),
    ]));
}

fn read_all(gs: &mut Gs) -> Vec<u8> {
    let mut out = Vec::new();
    while gs.download_available() > 0 {
        out.extend_from_slice(&gs.download_read().to_le_bytes());
    }
    out
}

/// Host->local followed by local->host of the same rectangle returns the uploaded bytes, in
/// every transfer format.
#[test]
fn download_roundtrip_all_formats() {
    // (psm, bw, w, h): sizes give whole quadwords.
    let cases: [(u64, u64, u64, u64); 13] = [
        (0x00, 2, 64, 16),  // CT32
        (0x01, 2, 64, 16),  // CT24
        (0x02, 2, 64, 16),  // CT16
        (0x0A, 2, 64, 16),  // CT16S
        (0x13, 2, 64, 16),  // T8
        (0x14, 2, 64, 16),  // T4
        (0x1B, 2, 64, 16),  // T8H
        (0x24, 2, 64, 16),  // T4HL
        (0x2C, 2, 64, 16),  // T4HH
        (0x30, 2, 64, 16),  // Z32
        (0x31, 2, 64, 16),  // Z24
        (0x32, 2, 64, 16),  // Z16
        (0x3A, 2, 64, 16),  // Z16S
    ];
    for (i, &(psm, bw, w, h)) in cases.iter().enumerate() {
        let mut gs = setup();
        gs.write_priv(0x1200_1040, 1); // BUSDIR: GS -> host
        let bytes = (w * h * bits_per_pixel(psm as u32) as u64 / 8) as usize;
        let data = lcg_bytes(bytes, 7 + i as u32);
        upload(&mut gs, 0x1000, bw, psm, w, h, &data);
        download(&mut gs, 0x1000, bw, psm, 0, 0, w, h);
        assert_eq!(gs.download_available() as usize, bytes / 16, "psm {psm:#x}");
        assert_eq!(read_all(&mut gs), data, "psm {psm:#x}");
        assert_eq!(gs.download_read(), 0, "empty FIFO reads 0");
    }
}

/// Sub-rectangles with an offset, padding of the last quadword, partial reads, BUSDIR, the CSR
/// FIFO field and reset.
#[test]
fn download_subrect_partial_busdir_csr() {
    let mut gs = setup();
    let mut data = Vec::new();
    for y in 0..16u32 {
        for x in 0..16u32 {
            data.extend_from_slice(&(0x8000_0000 | (y << 8) | x).to_le_bytes());
        }
    }
    upload(&mut gs, 0x800, 1, 0, 16, 16, &data);
    // 3x3 pixels at (5,7): 36 bytes -> 3 quadwords, zero padded.
    download(&mut gs, 0x800, 1, 0, 5, 7, 3, 3);
    let csr = |gs: &mut Gs| (gs.read_priv(0x1200_1000) >> 14) & 3;
    // BUSDIR = 0: nothing visible yet, CSR says not empty.
    assert_eq!(gs.download_available(), 0);
    assert_eq!(gs.download_read(), 0);
    assert_eq!(csr(&mut gs), 0);
    gs.write_priv(0x1200_1040, 1);
    assert!(gs.take_download_event(), "transfer start / BUSDIR change is signalled");
    let got = read_all(&mut gs);
    assert_eq!(got.len(), 48);
    let mut want = Vec::new();
    for y in 7..10u32 {
        for x in 5..8u32 {
            want.extend_from_slice(&(0x8000_0000 | (y << 8) | x).to_le_bytes());
        }
    }
    want.resize(48, 0);
    assert_eq!(got, want);
    assert_eq!(csr(&mut gs), 1, "FIFO empty");

    // Partial read: the next TRXDIR = 1 drops the rest.
    download(&mut gs, 0x800, 1, 0, 0, 0, 16, 16);
    assert_eq!(gs.download_available(), 64);
    let first = gs.download_read();
    assert_eq!(first as u32, 0x8000_0000);
    download(&mut gs, 0x800, 1, 0, 0, 15, 4, 1);
    assert_eq!(gs.download_available(), 1);
    assert_eq!(gs.download_read() as u32, 0x8000_0F00);

    // CSR RESET drops pending data.
    download(&mut gs, 0x800, 1, 0, 0, 0, 16, 16);
    gs.write_priv(0x1200_1000, 1 << 9);
    assert_eq!(gs.download_available(), 0);
    assert_eq!(csr(&mut gs), 1);
}

/// The data reflects every drawing command before TRXDIR, not later ones.
#[test]
fn download_sees_earlier_draws_only() {
    let mut gs = setup();
    gs.write_priv(0x1200_1040, 1);
    sprite(&mut gs, 6, rgba(10, 20, 30, 40), 0, 0, 8, 8, 0);
    download(&mut gs, 0, 10, 0, 0, 0, 4, 1);
    sprite(&mut gs, 6, rgba(99, 99, 99, 99), 0, 0, 8, 8, 0);
    let q = gs.download_read();
    assert_eq!(q as u32, u32::from_le_bytes([10, 20, 30, 40]));
    assert_eq!(px(&gs, 0, 0), u32::from_le_bytes([99, 99, 99, 99]));
}
