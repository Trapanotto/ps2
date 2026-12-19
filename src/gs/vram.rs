//! GS local memory (4 MB) addressing: the real block/column swizzled page layouts.
//!
//! VRAM is stored as 1M little-endian 32-bit words. Every pixel storage format addresses it in
//! its own unit (words, halfwords, bytes or nibbles); `Swizzle::addr` returns that unit index.

use std::sync::OnceLock;

pub const VRAM_WORDS: usize = 1 << 20;

pub const PSMCT32: u32 = 0x00;
pub const PSMCT24: u32 = 0x01;
pub const PSMCT16: u32 = 0x02;
pub const PSMCT16S: u32 = 0x0A;
pub const PSMT8: u32 = 0x13;
pub const PSMT4: u32 = 0x14;
pub const PSMT8H: u32 = 0x1B;
pub const PSMT4HL: u32 = 0x24;
pub const PSMT4HH: u32 = 0x2C;
pub const PSMZ32: u32 = 0x30;
pub const PSMZ24: u32 = 0x31;
pub const PSMZ16: u32 = 0x32;
pub const PSMZ16S: u32 = 0x3A;

/// Per-layout page geometry plus a precomputed (x, y) -> unit-offset-within-page table.
pub struct Swizzle {
    pw_shift: u32,
    ph_shift: u32,
    /// log2 of addressing units per 256-byte block.
    unit_shift: u32,
    /// Units in the whole VRAM minus one.
    mask: u32,
    table: Box<[u32]>,
    /// The in-page offset table is additively separable: `table[y][x] = sx[x] + sy[y]`
    /// (wrapping). True for the 32-bit layouts (their block and column orders interleave x and
    /// y bits); used by `SepAddr`.
    sep: Option<(Box<[u32]>, Box<[u32]>)>,
}

impl Swizzle {
    fn build(
        pw_shift: u32,
        ph_shift: u32,
        bw_shift: u32,
        bh_shift: u32,
        unit_shift: u32,
        blocks: &[u8; 32],
        col: fn(u32, u32) -> u32,
    ) -> Self {
        let pw = 1u32 << pw_shift;
        let ph = 1u32 << ph_shift;
        let bpr = pw >> bw_shift;
        // Padded so that every row start has 128 entries after it (see `RowAddr`).
        let mut table = vec![0u32; (pw * ph) as usize + 128];
        for y in 0..ph {
            for x in 0..pw {
                let blk = blocks[((y >> bh_shift) * bpr + (x >> bw_shift)) as usize] as u32;
                let c = col(x & ((1 << bw_shift) - 1), y & ((1 << bh_shift) - 1));
                table[(y * pw + x) as usize] = (blk << unit_shift) | c;
            }
        }
        let t = |x: u32, y: u32| table[(y * pw + x) as usize];
        let sx: Vec<u32> = (0..pw).map(|x| t(x, 0)).collect();
        let sy: Vec<u32> = (0..ph).map(|y| t(0, y).wrapping_sub(t(0, 0))).collect();
        let separable = (0..ph).all(|y| (0..pw).all(|x| t(x, y) == sx[x as usize].wrapping_add(sy[y as usize])));
        Swizzle {
            pw_shift,
            ph_shift,
            unit_shift,
            mask: ((VRAM_WORDS as u32) << (unit_shift - 6)) - 1,
            table: table.into_boxed_slice(),
            sep: separable.then(|| (sx.into_boxed_slice(), sy.into_boxed_slice())),
        }
    }

    /// Unit address of pixel (x, y) in a buffer at block `bp` with width `bw` (units of 64 px).
    #[inline(always)]
    pub fn addr(&self, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
        let x = x & 0x7FF;
        let y = y & 0x7FF;
        let ppr = (bw << 6) >> self.pw_shift;
        let page = (x >> self.pw_shift).wrapping_add((y >> self.ph_shift).wrapping_mul(ppr));
        let pw_mask = (1u32 << self.pw_shift) - 1;
        let ph_mask = (1u32 << self.ph_shift) - 1;
        let off = self.table[(((y & ph_mask) << self.pw_shift) | (x & pw_mask)) as usize];
        (bp << self.unit_shift)
            .wrapping_add(page << (self.unit_shift + 5))
            .wrapping_add(off)
            & self.mask
    }
}

/// Addressing of one pixel row of a buffer: `at(x)` equals `Swizzle::addr(bp, bw, x, y)`.
#[derive(Clone, Copy)]
pub struct RowAddr<'a> {
    base: u32,
    pw_shift: u32,
    pw_mask: u32,
    page_shift: u32,
    mask: u32,
    tab: &'a [u32; 128],
}

impl<'a> RowAddr<'a> {
    #[inline(always)]
    pub fn at(&self, x: u32) -> u32 {
        let x = x & 0x7FF;
        self.base
            .wrapping_add((x >> self.pw_shift) << self.page_shift)
            .wrapping_add(self.tab[(x & self.pw_mask & 127) as usize])
            & self.mask
    }

    /// `at` with constant geometry (see `Swizzle::addr_g`).
    #[inline(always)]
    pub fn at_g<const PWS: u32, const US: u32>(&self, x: u32) -> u32 {
        debug_assert!(self.pw_shift == PWS && self.page_shift == US + 5);
        let x = x & 0x7FF;
        self.base
            .wrapping_add((x >> PWS) << (US + 5))
            .wrapping_add(self.tab[(x & ((1 << PWS) - 1) & 127) as usize])
            & (((VRAM_WORDS as u32) << (US - 6)) - 1)
    }

    /// `at` for a row of a 32-bit layout (PSMCT32 / PSMZ32 geometry, see `Swizzle::is32`):
    /// constant shifts and masks.
    #[inline(always)]
    pub fn at32(&self, x: u32) -> u32 {
        let x = x & 0x7FF;
        self.base.wrapping_add((x >> 6) << 11).wrapping_add(self.tab[(x & 63) as usize])
            & (VRAM_WORDS as u32 - 1)
    }
}

impl Swizzle {
    /// `addr` with the page geometry given as constants (must match this layout's geometry:
    /// `PWS`/`PHS` = log2 page width/height, `US` = log2 units per block).
    #[inline(always)]
    pub fn addr_g<const PWS: u32, const PHS: u32, const US: u32>(&self, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
        debug_assert!(self.pw_shift == PWS && self.ph_shift == PHS && self.unit_shift == US);
        let x = x & 0x7FF;
        let y = y & 0x7FF;
        let ppr = (bw << 6) >> PWS;
        let page = (x >> PWS).wrapping_add((y >> PHS).wrapping_mul(ppr));
        let i = (((y & ((1 << PHS) - 1)) << PWS) | (x & ((1 << PWS) - 1))) as usize;
        (bp << US).wrapping_add(page << (US + 5)).wrapping_add(self.table[i & 0x3FFF])
            & (((VRAM_WORDS as u32) << (US - 6)) - 1)
    }

    /// 8 KB page index of unit address `a`.
    #[inline(always)]
    pub fn page_of(&self, a: u32) -> u32 {
        a >> (self.unit_shift + 5)
    }

    /// Page size in pixels (width, height).
    pub fn page_size(&self) -> (u32, u32) {
        (1 << self.pw_shift, 1 << self.ph_shift)
    }

    /// log2 of the page size in pixels (width, height).
    #[inline(always)]
    pub fn page_shifts(&self) -> (u32, u32) {
        (self.pw_shift, self.ph_shift)
    }

    /// True for the PSMCT32 / PSMZ32 page geometry (64x32 pixels, word units).
    pub fn is32(&self) -> bool {
        self.pw_shift == 6 && self.ph_shift == 5 && self.unit_shift == 6
    }

    /// Precompute the y-dependent part of `addr` for row `y`.
    #[inline(always)]
    pub fn row(&self, bp: u32, bw: u32, y: u32) -> RowAddr<'_> {
        let y = y & 0x7FF;
        let ppr = (bw << 6) >> self.pw_shift;
        let page_shift = self.unit_shift + 5;
        let ph_mask = (1u32 << self.ph_shift) - 1;
        let pw = 1usize << self.pw_shift;
        let start = ((y & ph_mask) as usize) << self.pw_shift;
        RowAddr {
            base: (bp << self.unit_shift)
                .wrapping_add((y >> self.ph_shift).wrapping_mul(ppr) << page_shift),
            pw_shift: self.pw_shift,
            pw_mask: pw as u32 - 1,
            page_shift,
            mask: self.mask,
            tab: self.table[start..start + 128].try_into().unwrap(),
        }
    }
}

/// Separable addressing (see `Swizzle::sep`): `addr(bp, bw, x, y) == (y_part(bp, bw, y) +`
/// `x_part(x)) & mask`, so x parts can be computed once per column and y parts once per row.
#[derive(Clone, Copy)]
pub struct SepAddr<'a> {
    s: &'a Swizzle,
    sx: &'a [u32],
    sy: &'a [u32],
}

impl<'a> SepAddr<'a> {
    #[inline(always)]
    pub fn x_part(&self, x: u32) -> u32 {
        let x = x & 0x7FF;
        ((x >> self.s.pw_shift) << (self.s.unit_shift + 5)).wrapping_add(self.sx[(x & ((1 << self.s.pw_shift) - 1)) as usize])
    }

    #[inline(always)]
    pub fn y_part(&self, bp: u32, bw: u32, y: u32) -> u32 {
        let y = y & 0x7FF;
        let ppr = (bw << 6) >> self.s.pw_shift;
        (bp << self.s.unit_shift)
            .wrapping_add((y >> self.s.ph_shift).wrapping_mul(ppr) << (self.s.unit_shift + 5))
            .wrapping_add(self.sy[(y & ((1 << self.s.ph_shift) - 1)) as usize])
    }

    pub fn mask(&self) -> u32 {
        self.s.mask
    }
}

impl Swizzle {
    /// Separable form of this layout's addressing, if it has one.
    pub fn sep(&self) -> Option<SepAddr<'_>> {
        self.sep.as_ref().map(|(sx, sy)| SepAddr { s: self, sx, sy })
    }
}

// Block arrangement within a page (row-major over the page's block grid).
const BT32: [u8; 32] = [
    0, 1, 4, 5, 16, 17, 20, 21, 2, 3, 6, 7, 18, 19, 22, 23, 8, 9, 12, 13, 24, 25, 28, 29, 10, 11,
    14, 15, 26, 27, 30, 31,
];
const BTZ32: [u8; 32] = [
    24, 25, 28, 29, 8, 9, 12, 13, 26, 27, 30, 31, 10, 11, 14, 15, 16, 17, 20, 21, 0, 1, 4, 5, 18,
    19, 22, 23, 2, 3, 6, 7,
];
const BT16: [u8; 32] = [
    0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15, 16, 18, 24, 26, 17, 19, 25, 27, 20, 22,
    28, 30, 21, 23, 29, 31,
];
const BT16S: [u8; 32] = [
    0, 2, 16, 18, 1, 3, 17, 19, 8, 10, 24, 26, 9, 11, 25, 27, 4, 6, 20, 22, 5, 7, 21, 23, 12, 14,
    28, 30, 13, 15, 29, 31,
];
const BTZ16: [u8; 32] = [
    24, 26, 16, 18, 25, 27, 17, 19, 28, 30, 20, 22, 29, 31, 21, 23, 8, 10, 0, 2, 9, 11, 1, 3, 12,
    14, 4, 6, 13, 15, 5, 7,
];
const BTZ16S: [u8; 32] = [
    24, 26, 8, 10, 25, 27, 9, 11, 16, 18, 0, 2, 17, 19, 1, 3, 28, 30, 12, 14, 29, 31, 13, 15, 20,
    22, 4, 6, 21, 23, 5, 7,
];

/// Word index inside an 8x8 PSMCT32 block.
pub(super) fn col32(x: u32, y: u32) -> u32 {
    (x & 1) | ((y & 1) << 1) | ((x >> 1) << 2) | ((y >> 1) << 4)
}
/// Halfword index inside a 16x8 PSMCT16 block.
pub(super) fn col16(x: u32, y: u32) -> u32 {
    ((x >> 3) & 1) | ((x & 1) << 1) | (((x >> 1) & 3) << 3) | ((y & 1) << 2) | ((y >> 1) << 5)
}
/// Byte index inside a 16x16 PSMT8 block.
pub(super) fn col8(x: u32, y: u32) -> u32 {
    let swap = ((y >> 1) ^ (y >> 2)) & 1;
    let xs = x ^ (swap << 2);
    (y >> 2) * 64
        + (((xs & 1) << 2) | (((xs >> 1) & 3) << 4) | ((xs >> 3) << 1))
        + ((y & 1) << 3)
        + ((y >> 1) & 1)
}
/// Nibble index inside a 32x16 PSMT4 block.
pub(super) fn col4(x: u32, y: u32) -> u32 {
    let swap = ((y >> 1) ^ (y >> 2)) & 1;
    let xs = x ^ (swap << 2);
    (y >> 2) * 128
        + (((xs & 1) << 3) | (((xs >> 1) & 3) << 5) | ((xs >> 3) << 1))
        + ((y & 1) << 4)
        + ((y >> 1) & 1)
}

pub struct Tables {
    pub ct32: Swizzle,
    pub z32: Swizzle,
    pub ct16: Swizzle,
    pub ct16s: Swizzle,
    pub z16: Swizzle,
    pub z16s: Swizzle,
    pub t8: Swizzle,
    pub t4: Swizzle,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn build_tables() -> Tables {
    Tables {
        ct32: Swizzle::build(6, 5, 3, 3, 6, &BT32, col32),
        z32: Swizzle::build(6, 5, 3, 3, 6, &BTZ32, col32),
        ct16: Swizzle::build(6, 6, 4, 3, 7, &BT16, col16),
        ct16s: Swizzle::build(6, 6, 4, 3, 7, &BT16S, col16),
        z16: Swizzle::build(6, 6, 4, 3, 7, &BTZ16, col16),
        z16s: Swizzle::build(6, 6, 4, 3, 7, &BTZ16S, col16),
        t8: Swizzle::build(7, 6, 4, 4, 8, &BT32, col8),
        t4: Swizzle::build(7, 7, 5, 4, 9, &BT16, col4),
    }
}

/// Swizzle layout used by pixel storage mode `psm`.
pub fn swizzle(psm: u32) -> &'static Swizzle {
    let t = TABLES.get_or_init(build_tables);
    match psm {
        PSMCT16 => &t.ct16,
        PSMCT16S => &t.ct16s,
        PSMT8 => &t.t8,
        PSMT4 => &t.t4,
        PSMZ32 | PSMZ24 => &t.z32,
        PSMZ16 => &t.z16,
        PSMZ16S => &t.z16s,
        _ => &t.ct32,
    }
}

pub fn is_indexed(psm: u32) -> bool {
    matches!(psm, PSMT8 | PSMT4 | PSMT8H | PSMT4HL | PSMT4HH)
}

#[inline(always)]
pub fn rd16(m: &[u32], a: u32) -> u32 {
    (m[(a >> 1) as usize] >> ((a & 1) << 4)) & 0xFFFF
}
#[inline(always)]
pub fn wr16(m: &mut [u32], a: u32, v: u32) {
    let i = (a >> 1) as usize;
    let s = (a & 1) << 4;
    m[i] = (m[i] & !(0xFFFF << s)) | ((v & 0xFFFF) << s);
}
#[inline(always)]
pub fn rd8(m: &[u32], a: u32) -> u32 {
    (m[(a >> 2) as usize] >> ((a & 3) << 3)) & 0xFF
}
#[inline(always)]
pub fn wr8(m: &mut [u32], a: u32, v: u32) {
    let i = (a >> 2) as usize;
    let s = (a & 3) << 3;
    m[i] = (m[i] & !(0xFF << s)) | ((v & 0xFF) << s);
}
#[inline(always)]
pub fn rd4(m: &[u32], a: u32) -> u32 {
    (m[(a >> 3) as usize] >> ((a & 7) << 2)) & 0xF
}
#[inline(always)]
pub fn wr4(m: &mut [u32], a: u32, v: u32) {
    let i = (a >> 3) as usize;
    let s = (a & 7) << 2;
    m[i] = (m[i] & !(0xF << s)) | ((v & 0xF) << s);
}

/// Raw pixel value of format `psm` (indices for palettized formats, 24-bit for CT24/Z24).
pub fn read_pixel(m: &[u32], psm: u32, bp: u32, bw: u32, x: u32, y: u32) -> u32 {
    let a = swizzle(psm).addr(bp, bw, x, y);
    match psm {
        PSMCT24 | PSMZ24 => m[a as usize] & 0xFF_FFFF,
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => rd16(m, a),
        PSMT8 => rd8(m, a),
        PSMT4 => rd4(m, a),
        PSMT8H => m[a as usize] >> 24,
        PSMT4HL => (m[a as usize] >> 24) & 0xF,
        PSMT4HH => m[a as usize] >> 28,
        _ => m[a as usize],
    }
}

/// Write a raw pixel value of format `psm`, preserving bits the format does not own.
pub fn write_pixel(m: &mut [u32], psm: u32, bp: u32, bw: u32, x: u32, y: u32, v: u32) {
    write_at(m, psm, swizzle(psm).addr(bp, bw, x, y), v);
}

/// Write a raw pixel value of format `psm` at unit address `a` (from `swizzle(psm).addr`).
#[inline(always)]
pub fn write_at(m: &mut [u32], psm: u32, a: u32, v: u32) {
    let i = a as usize;
    match psm {
        PSMCT24 | PSMZ24 => m[i] = (m[i] & 0xFF00_0000) | (v & 0xFF_FFFF),
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => wr16(m, a, v),
        PSMT8 => wr8(m, a, v),
        PSMT4 => wr4(m, a, v),
        PSMT8H => m[i] = (m[i] & 0x00FF_FFFF) | (v << 24),
        PSMT4HL => m[i] = (m[i] & 0xF0FF_FFFF) | ((v & 0xF) << 24),
        PSMT4HH => m[i] = (m[i] & 0x0FFF_FFFF) | ((v & 0xF) << 28),
        _ => m[i] = v,
    }
}

/// Bits per pixel of a transfer in format `psm`.
pub fn bits_per_pixel(psm: u32) -> u32 {
    match psm {
        PSMCT24 | PSMZ24 => 24,
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => 16,
        PSMT8 | PSMT8H => 8,
        PSMT4 | PSMT4HL | PSMT4HH => 4,
        _ => 32,
    }
}
