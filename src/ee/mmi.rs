//! MMI (primary opcode 0x1C): 128-bit multimedia instructions plus MADD/MULT1/DIV1 etc.
//!
//! Cycle costs returned by `execute`:
//!
//! | class                                                        | cycles |
//! |--------------------------------------------------------------|--------|
//! | simple parallel ops, moves, shifts, PLZCW, PMFHL/PMTHL       | 1      |
//! | MADD/MADDU/MULT1/MULTU1/MADD1/MADDU1, PMULT*/PMADD*/PMSUB*/PHM* | 4   |
//! | DIV1/DIVU1/PDIVW/PDIVUW/PDIVBW                               | 37     |
//!
//! Results written to a GPR never touch r0.

use super::Ee;

// ---------------------------------------------------------------- helpers

macro_rules! lane_fn {
    ($name:ident, $t:ty, $n:expr) => {
        #[inline]
        fn $name(a: u128, b: u128, f: impl Fn($t, $t) -> $t) -> u128 {
            let mut r = 0u128;
            for i in 0..$n {
                let s = i * (128 / $n);
                r |= (f((a >> s) as $t, (b >> s) as $t) as u128) << s;
            }
            r
        }
    };
}
lane_fn!(zw, u32, 4);
lane_fn!(zh, u16, 8);
lane_fn!(zb, u8, 16);

#[inline]
fn lane(x: u128, bits: u32, i: u32) -> u128 {
    (x >> (bits * i)) & ((1u128 << bits) - 1)
}

/// Interleave the low (or high) half of the lanes: rt in even lanes, rs in odd lanes.
fn ext(rs: u128, rt: u128, bits: u32, upper: bool) -> u128 {
    let n = 128 / bits;
    let half = n / 2;
    let base = if upper { half } else { 0 };
    let mut r = 0u128;
    for i in 0..half {
        r |= lane(rt, bits, base + i) << (bits * 2 * i);
        r |= lane(rs, bits, base + i) << (bits * (2 * i + 1));
    }
    r
}

/// Pack even lanes: low half from rt, high half from rs.
fn ppac(rs: u128, rt: u128, bits: u32) -> u128 {
    let half = 128 / bits / 2;
    let mut r = 0u128;
    for i in 0..half {
        r |= lane(rt, bits, 2 * i) << (bits * i);
        r |= lane(rs, bits, 2 * i) << (bits * (half + i));
    }
    r
}

/// Lane permutation: output lane i = input lane idx[i].
fn perm(x: u128, bits: u32, idx: &[u32]) -> u128 {
    let mut r = 0u128;
    for (i, &s) in idx.iter().enumerate() {
        r |= lane(x, bits, s) << (bits * i as u32);
    }
    r
}

#[inline]
fn rg(ee: &Ee, r: usize) -> u128 {
    if r == 0 {
        0
    } else {
        ee.gpr[r]
    }
}

#[inline]
fn wr(ee: &mut Ee, r: usize, v: u128) {
    if r != 0 {
        ee.gpr[r] = v;
    }
}

#[inline]
fn wr64(ee: &mut Ee, r: usize, v: u64) {
    if r != 0 {
        ee.gpr[r] = (ee.gpr[r] & !(u64::MAX as u128)) | v as u128;
    }
}

#[inline]
fn put64(x: &mut u128, half: u32, v: u64) {
    let sh = 64 * half;
    *x = (*x & !((u64::MAX as u128) << sh)) | ((v as u128) << sh);
}

#[inline]
fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

#[inline]
fn ul(x: u128, i: u32) -> u32 {
    (x >> (32 * i)) as u32
}

#[inline]
fn set_ul(x: &mut u128, i: u32, v: u32) {
    *x = (*x & !(0xFFFF_FFFFu128 << (32 * i))) | ((v as u128) << (32 * i));
}

/// Signed 32-bit division with R5900 edge cases. Returns (quotient, remainder).
fn div_s(a: i32, b: i32) -> (i32, i32) {
    if b == 0 {
        (if a < 0 { 1 } else { -1 }, a)
    } else if a == i32::MIN && b == -1 {
        (i32::MIN, 0)
    } else {
        (a / b, a % b)
    }
}

fn div_u(a: u32, b: u32) -> (u32, u32) {
    if b == 0 {
        (u32::MAX, a)
    } else {
        (a / b, a % b)
    }
}

/// Write LO/HI half `h` (0 = LO/HI, 1 = LO1/HI1), sign-extending both 32-bit values.
fn set_lohi(ee: &mut Ee, h: u32, lo: u32, hi: u32) {
    put64(&mut ee.lo, h, sx(lo));
    put64(&mut ee.hi, h, sx(hi));
}

fn get_acc(ee: &Ee, h: u32) -> (u32, u32) {
    (ul(ee.lo, 2 * h), ul(ee.hi, 2 * h))
}

fn sat16(v: i32) -> u16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16
}

// ---------------------------------------------------------------- execute

/// Execute an MMI-class instruction. Returns the cycle cost.
pub fn execute(ee: &mut Ee, op: u32) -> u32 {
    let rs = ((op >> 21) & 31) as usize;
    let rt = ((op >> 16) & 31) as usize;
    let rd = ((op >> 11) & 31) as usize;
    let sa = (op >> 6) & 31;
    let a = rg(ee, rs);
    let b = rg(ee, rt);
    match op & 0x3F {
        // MADD / MADDU / MADD1 / MADDU1
        f @ (0x00 | 0x01 | 0x20 | 0x21) => {
            let h = if f >= 0x20 { 1 } else { 0 };
            let (lo, hi) = get_acc(ee, h);
            let acc = ((hi as u64) << 32) | lo as u64;
            let r = if f & 1 == 0 {
                acc.wrapping_add(((a as i32 as i64) * (b as i32 as i64)) as u64)
            } else {
                acc.wrapping_add((a as u32 as u64) * (b as u32 as u64))
            };
            set_lohi(ee, h, r as u32, (r >> 32) as u32);
            wr64(ee, rd, sx(r as u32));
            4
        }
        0x04 => {
            // PLZCW
            let cnt = |w: u32| -> u32 {
                let v = if w >> 31 != 0 { !w } else { w };
                v.leading_zeros() - 1
            };
            let r = (cnt(a as u32) as u64) | ((cnt((a >> 32) as u32) as u64) << 32);
            wr64(ee, rd, r);
            1
        }
        0x08 => mmi0(ee, a, b, rd, sa),
        0x09 => mmi2(ee, a, b, rd, sa),
        0x10 => {
            wr64(ee, rd, (ee.hi >> 64) as u64);
            1
        }
        0x11 => {
            put64(&mut ee.hi, 1, a as u64);
            1
        }
        0x12 => {
            wr64(ee, rd, (ee.lo >> 64) as u64);
            1
        }
        0x13 => {
            put64(&mut ee.lo, 1, a as u64);
            1
        }
        // MULT1 / MULTU1
        0x18 | 0x19 => {
            let r = if op & 1 == 0 {
                ((a as i32 as i64) * (b as i32 as i64)) as u64
            } else {
                (a as u32 as u64) * (b as u32 as u64)
            };
            set_lohi(ee, 1, r as u32, (r >> 32) as u32);
            wr64(ee, rd, sx(r as u32));
            4
        }
        0x1A => {
            let (q, r) = div_s(a as i32, b as i32);
            set_lohi(ee, 1, q as u32, r as u32);
            37
        }
        0x1B => {
            let (q, r) = div_u(a as u32, b as u32);
            set_lohi(ee, 1, q, r);
            37
        }
        0x28 => mmi1(ee, a, b, rd, sa),
        0x29 => mmi3(ee, a, b, rd, sa),
        0x30 => {
            pmfhl(ee, rd, sa);
            1
        }
        0x31 => {
            // PMTHL.LW
            set_ul(&mut ee.lo, 0, ul(a, 0));
            set_ul(&mut ee.hi, 0, ul(a, 1));
            set_ul(&mut ee.lo, 2, ul(a, 2));
            set_ul(&mut ee.hi, 2, ul(a, 3));
            1
        }
        0x34 => {
            let s = sa & 15;
            wr(ee, rd, zh(b, b, |x, _| x << s));
            1
        }
        0x36 => {
            let s = sa & 15;
            wr(ee, rd, zh(b, b, |x, _| x >> s));
            1
        }
        0x37 => {
            let s = sa & 15;
            wr(ee, rd, zh(b, b, |x, _| ((x as i16) >> s) as u16));
            1
        }
        0x3C => {
            wr(ee, rd, zw(b, b, |x, _| x << sa));
            1
        }
        0x3E => {
            wr(ee, rd, zw(b, b, |x, _| x >> sa));
            1
        }
        0x3F => {
            wr(ee, rd, zw(b, b, |x, _| ((x as i32) >> sa) as u32));
            1
        }
        _ => 1,
    }
}

fn pmfhl(ee: &mut Ee, rd: usize, fmt: u32) {
    let (lo, hi) = (ee.lo, ee.hi);
    let r = match fmt {
        0 => {
            // LW
            (ul(lo, 0) as u128)
                | ((ul(hi, 0) as u128) << 32)
                | ((ul(lo, 2) as u128) << 64)
                | ((ul(hi, 2) as u128) << 96)
        }
        1 => {
            // UW
            (ul(lo, 1) as u128)
                | ((ul(hi, 1) as u128) << 32)
                | ((ul(lo, 3) as u128) << 64)
                | ((ul(hi, 3) as u128) << 96)
        }
        2 => {
            // SLW
            let f = |h: u32| -> u64 {
                let v = (((ul(hi, 2 * h) as u64) << 32) | ul(lo, 2 * h) as u64) as i64;
                if v >= 0x7FFF_FFFF {
                    0x7FFF_FFFF
                } else if v <= -0x8000_0000 {
                    0xFFFF_FFFF_8000_0000
                } else {
                    v as i32 as i64 as u64
                }
            };
            (f(0) as u128) | ((f(1) as u128) << 64)
        }
        3 => {
            // LH
            let hw = |x: u128, i: u32| lane(x, 16, i);
            let src = [
                hw(lo, 0),
                hw(lo, 2),
                hw(hi, 0),
                hw(hi, 2),
                hw(lo, 4),
                hw(lo, 6),
                hw(hi, 4),
                hw(hi, 6),
            ];
            src.iter().enumerate().fold(0u128, |r, (i, &v)| r | (v << (16 * i)))
        }
        4 => {
            // SH
            let src = [
                ul(lo, 0),
                ul(lo, 1),
                ul(hi, 0),
                ul(hi, 1),
                ul(lo, 2),
                ul(lo, 3),
                ul(hi, 2),
                ul(hi, 3),
            ];
            src.iter()
                .enumerate()
                .fold(0u128, |r, (i, &v)| r | ((sat16(v as i32) as u128) << (16 * i)))
        }
        _ => return,
    };
    wr(ee, rd, r);
}

fn mask(c: bool) -> u32 {
    if c {
        u32::MAX
    } else {
        0
    }
}

fn mmi0(ee: &mut Ee, a: u128, b: u128, rd: usize, sub: u32) -> u32 {
    let r = match sub {
        0x00 => zw(a, b, |x, y| x.wrapping_add(y)),
        0x01 => zw(a, b, |x, y| x.wrapping_sub(y)),
        0x02 => zw(a, b, |x, y| mask((x as i32) > (y as i32))),
        0x03 => zw(a, b, |x, y| (x as i32).max(y as i32) as u32),
        0x04 => zh(a, b, |x, y| x.wrapping_add(y)),
        0x05 => zh(a, b, |x, y| x.wrapping_sub(y)),
        0x06 => zh(a, b, |x, y| if (x as i16) > (y as i16) { 0xFFFF } else { 0 }),
        0x07 => zh(a, b, |x, y| (x as i16).max(y as i16) as u16),
        0x08 => zb(a, b, |x, y| x.wrapping_add(y)),
        0x09 => zb(a, b, |x, y| x.wrapping_sub(y)),
        0x0A => zb(a, b, |x, y| if (x as i8) > (y as i8) { 0xFF } else { 0 }),
        0x10 => zw(a, b, |x, y| (x as i32).saturating_add(y as i32) as u32),
        0x11 => zw(a, b, |x, y| (x as i32).saturating_sub(y as i32) as u32),
        0x12 => ext(a, b, 32, false),
        0x13 => ppac(a, b, 32),
        0x14 => zh(a, b, |x, y| (x as i16).saturating_add(y as i16) as u16),
        0x15 => zh(a, b, |x, y| (x as i16).saturating_sub(y as i16) as u16),
        0x16 => ext(a, b, 16, false),
        0x17 => ppac(a, b, 16),
        0x18 => zb(a, b, |x, y| (x as i8).saturating_add(y as i8) as u8),
        0x19 => zb(a, b, |x, y| (x as i8).saturating_sub(y as i8) as u8),
        0x1A => ext(a, b, 8, false),
        0x1B => ppac(a, b, 8),
        0x1E => zw(b, b, |w, _| {
            ((w & 0x1F) << 3) | ((w & 0x3E0) << 6) | ((w & 0x7C00) << 9) | ((w & 0x8000) << 16)
        }),
        0x1F => zw(b, b, |w, _| {
            ((w & 0xF8) >> 3) | ((w & 0xF800) >> 6) | ((w & 0xF8_0000) >> 9) | ((w & 0x8000_0000) >> 16)
        }),
        _ => return 1,
    };
    wr(ee, rd, r);
    1
}

fn mmi1(ee: &mut Ee, a: u128, b: u128, rd: usize, sub: u32) -> u32 {
    let r = match sub {
        0x01 => zw(b, b, |x, _| (x as i32).unsigned_abs().min(0x7FFF_FFFF)),
        0x02 => zw(a, b, |x, y| mask(x == y)),
        0x03 => zw(a, b, |x, y| (x as i32).min(y as i32) as u32),
        0x04 => {
            // PADSBH: low four halfwords subtract, high four add.
            let mut r = 0u128;
            for i in 0..8u32 {
                let (x, y) = (lane(a, 16, i) as u16, lane(b, 16, i) as u16);
                let v = if i < 4 { x.wrapping_sub(y) } else { x.wrapping_add(y) };
                r |= (v as u128) << (16 * i);
            }
            r
        }
        0x05 => zh(b, b, |x, _| (x as i16).unsigned_abs().min(0x7FFF)),
        0x06 => zh(a, b, |x, y| if x == y { 0xFFFF } else { 0 }),
        0x07 => zh(a, b, |x, y| (x as i16).min(y as i16) as u16),
        0x0A => zb(a, b, |x, y| if x == y { 0xFF } else { 0 }),
        0x10 => zw(a, b, |x, y| x.saturating_add(y)),
        0x11 => zw(a, b, |x, y| x.saturating_sub(y)),
        0x12 => ext(a, b, 32, true),
        0x14 => zh(a, b, |x, y| x.saturating_add(y)),
        0x15 => zh(a, b, |x, y| x.saturating_sub(y)),
        0x16 => ext(a, b, 16, true),
        0x18 => zb(a, b, |x, y| x.saturating_add(y)),
        0x19 => zb(a, b, |x, y| x.saturating_sub(y)),
        0x1A => ext(a, b, 8, true),
        0x1B => {
            // QFSRV: (rs:rt) >> SA, low 128 bits.
            let s = ee.sa & 0x7F;
            if s == 0 {
                b
            } else {
                (b >> s) | (a << (128 - s))
            }
        }
        _ => return 1,
    };
    wr(ee, rd, r);
    1
}

/// PMULTW/PMADDW/PMSUBW (and unsigned variants). mode: 0 = mult, 1 = madd, 2 = msub.
fn pmulw(ee: &mut Ee, a: u128, b: u128, rd: usize, mode: u32, signed: bool) -> u32 {
    let mut out = 0u128;
    for l in 0..2u32 {
        let (x, y) = (ul(a, 2 * l), ul(b, 2 * l));
        let p = if signed {
            ((x as i32 as i64) * (y as i32 as i64)) as u64
        } else {
            (x as u64) * (y as u64)
        };
        let acc = ((ul(ee.hi, 2 * l) as u64) << 32) | ul(ee.lo, 2 * l) as u64;
        let r = match mode {
            0 => p,
            1 => acc.wrapping_add(p),
            _ => acc.wrapping_sub(p),
        };
        put64(&mut ee.lo, l, sx(r as u32));
        put64(&mut ee.hi, l, sx((r >> 32) as u32));
        out |= (r as u128) << (64 * l);
    }
    wr(ee, rd, out);
    4
}

/// Halfword multiplies. mode: 0 = PMULTH, 1 = PMADDH, 2 = PMSUBH, 3 = PHMADH, 4 = PHMSBH.
fn hmul(ee: &mut Ee, a: u128, b: u128, rd: usize, mode: u32) -> u32 {
    let mut p = [0i32; 8];
    for (i, v) in p.iter_mut().enumerate() {
        *v = (lane(a, 16, i as u32) as u16 as i16 as i32) * (lane(b, 16, i as u32) as u16 as i16 as i32);
    }
    if mode < 3 {
        // (is_hi, word index) destinations of the eight products.
        const MAP: [(bool, u32); 8] =
            [(false, 0), (false, 1), (true, 0), (true, 1), (false, 2), (false, 3), (true, 2), (true, 3)];
        for (i, &(hi, idx)) in MAP.iter().enumerate() {
            let reg = if hi { &mut ee.hi } else { &mut ee.lo };
            let cur = ul(*reg, idx);
            let v = p[i] as u32;
            let n = match mode {
                0 => v,
                1 => cur.wrapping_add(v),
                _ => cur.wrapping_sub(v),
            };
            set_ul(reg, idx, n);
        }
    } else {
        let pair = |k: usize| -> u32 {
            if mode == 3 {
                p[2 * k].wrapping_add(p[2 * k + 1]) as u32
            } else {
                p[2 * k + 1].wrapping_sub(p[2 * k]) as u32
            }
        };
        set_ul(&mut ee.lo, 0, pair(0));
        set_ul(&mut ee.hi, 0, pair(1));
        set_ul(&mut ee.lo, 2, pair(2));
        set_ul(&mut ee.hi, 2, pair(3));
        set_ul(&mut ee.lo, 1, p[1] as u32);
        set_ul(&mut ee.hi, 1, p[3] as u32);
        set_ul(&mut ee.lo, 3, p[5] as u32);
        set_ul(&mut ee.hi, 3, p[7] as u32);
    }
    let out = (ul(ee.lo, 0) as u128)
        | ((ul(ee.hi, 0) as u128) << 32)
        | ((ul(ee.lo, 2) as u128) << 64)
        | ((ul(ee.hi, 2) as u128) << 96);
    wr(ee, rd, out);
    4
}

fn pdiv(ee: &mut Ee, a: u128, b: u128, signed: bool) -> u32 {
    for l in 0..2u32 {
        let (x, y) = (ul(a, 2 * l), ul(b, 2 * l));
        let (q, r) = if signed {
            let (q, r) = div_s(x as i32, y as i32);
            (q as u32, r as u32)
        } else {
            div_u(x, y)
        };
        put64(&mut ee.lo, l, sx(q));
        put64(&mut ee.hi, l, sx(r));
    }
    37
}

fn mmi2(ee: &mut Ee, a: u128, b: u128, rd: usize, sub: u32) -> u32 {
    let r = match sub {
        0x00 => return pmulw(ee, a, b, rd, 1, true),
        0x04 => return pmulw(ee, a, b, rd, 2, true),
        0x0C => return pmulw(ee, a, b, rd, 0, true),
        0x02 | 0x03 => {
            let f = |l: u32| -> u64 {
                let s = ul(a, 2 * l) & 31;
                let v = ul(b, 2 * l);
                sx(if sub == 2 { v << s } else { v >> s })
            };
            (f(0) as u128) | ((f(1) as u128) << 64)
        }
        0x08 => ee.hi,
        0x09 => ee.lo,
        0x0A => {
            let mut r = 0u128;
            for i in 0..4u32 {
                r |= lane(b, 16, i) << (32 * i);
                r |= lane(a, 16, 4 + i) << (32 * i + 16);
            }
            r
        }
        0x0D => return pdiv_wr(ee, a, b, true),
        0x0E => (b as u64 as u128) | ((a as u64 as u128) << 64),
        0x10 => return hmul(ee, a, b, rd, 1),
        0x11 => return hmul(ee, a, b, rd, 3),
        0x12 => a & b,
        0x13 => a ^ b,
        0x14 => return hmul(ee, a, b, rd, 2),
        0x15 => return hmul(ee, a, b, rd, 4),
        0x1A => perm(b, 16, &[2, 1, 0, 3, 6, 5, 4, 7]),
        0x1B => perm(b, 16, &[3, 2, 1, 0, 7, 6, 5, 4]),
        0x1C => return hmul(ee, a, b, rd, 0),
        0x1D => {
            let d = lane(b, 16, 0) as u16 as i16 as i32;
            for i in 0..4u32 {
                let (q, r) = div_s(ul(a, i) as i32, d);
                set_ul(&mut ee.lo, i, q as u32);
                set_ul(&mut ee.hi, i, r as u32);
            }
            return 37;
        }
        0x1E => perm(b, 32, &[2, 1, 0, 3]),
        0x1F => perm(b, 32, &[1, 2, 0, 3]),
        _ => return 1,
    };
    wr(ee, rd, r);
    1
}

fn pdiv_wr(ee: &mut Ee, a: u128, b: u128, signed: bool) -> u32 {
    pdiv(ee, a, b, signed)
}

fn mmi3(ee: &mut Ee, a: u128, b: u128, rd: usize, sub: u32) -> u32 {
    let r = match sub {
        0x00 => return pmulw(ee, a, b, rd, 1, false),
        0x03 => {
            let f = |l: u32| -> u64 {
                let s = ul(a, 2 * l) & 31;
                sx(((ul(b, 2 * l) as i32) >> s) as u32)
            };
            (f(0) as u128) | ((f(1) as u128) << 64)
        }
        0x08 => {
            ee.hi = a;
            return 1;
        }
        0x09 => {
            ee.lo = a;
            return 1;
        }
        0x0A => {
            let mut r = 0u128;
            for i in 0..4u32 {
                r |= lane(b, 16, 2 * i) << (32 * i);
                r |= lane(a, 16, 2 * i) << (32 * i + 16);
            }
            r
        }
        0x0C => return pmulw(ee, a, b, rd, 0, false),
        0x0D => return pdiv_wr(ee, a, b, false),
        0x0E => (a >> 64) | ((b >> 64) << 64),
        0x12 => a | b,
        0x13 => !(a | b),
        0x1A => perm(b, 16, &[0, 2, 1, 3, 4, 6, 5, 7]),
        0x1B => perm(b, 16, &[0, 0, 0, 0, 4, 4, 4, 4]),
        0x1E => perm(b, 32, &[0, 2, 1, 3]),
        _ => return 1,
    };
    wr(ee, rd, r);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(funct: u32, sub: u32, rs: u32, rt: u32, rd: u32) -> u32 {
        (0x1C << 26) | (rs << 21) | (rt << 16) | (rd << 11) | (sub << 6) | funct
    }
    const MMI0: u32 = 0x08;
    const MMI1: u32 = 0x28;
    const MMI2: u32 = 0x09;
    const MMI3: u32 = 0x29;

    /// Run `funct/sub` with rs=r1 (a), rt=r2 (b), rd=r3; return r3.
    fn run(funct: u32, sub: u32, a: u128, b: u128) -> u128 {
        let mut ee = Ee::new();
        ee.gpr[1] = a;
        ee.gpr[2] = b;
        execute(&mut ee, enc(funct, sub, 1, 2, 3));
        ee.gpr[3]
    }

    fn w(x: [u32; 4]) -> u128 {
        x.iter().enumerate().fold(0, |r, (i, &v)| r | ((v as u128) << (32 * i)))
    }
    fn h(x: [u16; 8]) -> u128 {
        x.iter().enumerate().fold(0, |r, (i, &v)| r | ((v as u128) << (16 * i)))
    }
    fn bb(x: [u8; 16]) -> u128 {
        x.iter().enumerate().fold(0, |r, (i, &v)| r | ((v as u128) << (8 * i)))
    }

    #[test]
    fn r0_never_written() {
        let mut ee = Ee::new();
        ee.gpr[1] = 5;
        ee.gpr[2] = 7;
        execute(&mut ee, enc(MMI0, 0, 1, 2, 0));
        assert_eq!(ee.gpr[0], 0);
        execute(&mut ee, enc(0x12, 0, 0, 0, 0)); // MFLO1 -> r0
        execute(&mut ee, enc(0x18, 0, 1, 2, 0)); // MULT1 -> r0
        assert_eq!(ee.gpr[0], 0);
    }

    #[test]
    fn add_sub_cmp_minmax() {
        let a = w([1, 0xFFFF_FFFF, 0x7FFF_FFFF, 5]);
        let b = w([2, 1, 1, 5]);
        assert_eq!(run(MMI0, 0x00, a, b), w([3, 0, 0x8000_0000, 10]));
        assert_eq!(run(MMI0, 0x01, a, b), w([0xFFFF_FFFF, 0xFFFF_FFFE, 0x7FFF_FFFE, 0]));
        assert_eq!(run(MMI0, 0x02, a, b), w([0, 0, u32::MAX, 0]));
        assert_eq!(run(MMI0, 0x03, a, b), w([2, 1, 0x7FFF_FFFF, 5]));
        assert_eq!(run(MMI1, 0x03, a, b), w([1, 0xFFFF_FFFF, 1, 5]));
        assert_eq!(run(MMI1, 0x02, a, b), w([0, 0, 0, u32::MAX]));
        let ha = h([1, 0xFFFF, 0x7FFF, 5, 0, 0, 0, 0]);
        let hb = h([2, 1, 1, 5, 0, 0, 0, 0]);
        assert_eq!(run(MMI0, 0x04, ha, hb), h([3, 0, 0x8000, 10, 0, 0, 0, 0]));
        assert_eq!(run(MMI0, 0x05, ha, hb), h([0xFFFF, 0xFFFE, 0x7FFE, 0, 0, 0, 0, 0]));
        assert_eq!(run(MMI0, 0x06, ha, hb), h([0, 0, 0xFFFF, 0, 0, 0, 0, 0]));
        assert_eq!(run(MMI0, 0x07, ha, hb), h([2, 1, 0x7FFF, 5, 0, 0, 0, 0]));
        assert_eq!(run(MMI1, 0x07, ha, hb), h([1, 0xFFFF, 1, 5, 0, 0, 0, 0]));
        assert_eq!(run(MMI1, 0x06, ha, hb), h([0, 0, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF]));
        let mut x = [0u8; 16];
        let mut y = [0u8; 16];
        x[0] = 200;
        y[0] = 100;
        x[1] = 0xFF;
        y[1] = 1;
        assert_eq!(run(MMI0, 0x08, bb(x), bb(y)) & 0xFFFF, 0x002C);
        assert_eq!(run(MMI0, 0x09, bb(x), bb(y)) & 0xFFFF, 100 | (0xFE << 8));
        assert_eq!(run(MMI0, 0x0A, bb(x), bb(y)) & 0xFFFF, 0x0000);
    }

    #[test]
    fn saturating() {
        let a = w([0x7FFF_FFFF, 0x8000_0000, 1, 0]);
        let b = w([1, 0xFFFF_FFFF, 1, 0]);
        assert_eq!(run(MMI0, 0x10, a, b), w([0x7FFF_FFFF, 0x8000_0000, 2, 0]));
        assert_eq!(run(MMI0, 0x11, a, b), w([0x7FFF_FFFE, 0x8000_0001, 0, 0]));
        assert_eq!(run(MMI0, 0x11, w([0x8000_0000, 0, 0, 0]), w([1, 0, 0, 0])), w([0x8000_0000, 0, 0, 0]));
        let ha = h([0x7FFF, 0x8000, 0, 0, 0, 0, 0, 0]);
        let hb = h([1, 0xFFFF, 0, 0, 0, 0, 0, 0]);
        assert_eq!(run(MMI0, 0x14, ha, hb), h([0x7FFF, 0x8000, 0, 0, 0, 0, 0, 0]));
        assert_eq!(run(MMI0, 0x15, ha, hb), h([0x7FFE, 0x8001, 0, 0, 0, 0, 0, 0]));
        let ba = bb([127, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let bc = bb([1, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(run(MMI0, 0x18, ba, bc) & 0xFFFF, 0x807F);
        assert_eq!(run(MMI0, 0x19, ba, bc) & 0xFFFF, 0x817E);
        // unsigned
        assert_eq!(run(MMI1, 0x10, w([0xFFFF_FFFF, 5, 0, 0]), w([1, 3, 0, 0])), w([0xFFFF_FFFF, 8, 0, 0]));
        assert_eq!(run(MMI1, 0x11, w([1, 5, 0, 0]), w([2, 3, 0, 0])), w([0, 2, 0, 0]));
        assert_eq!(run(MMI1, 0x14, h([0xFFFF, 1, 0, 0, 0, 0, 0, 0]), h([1, 2, 0, 0, 0, 0, 0, 0])), h([0xFFFF, 3, 0, 0, 0, 0, 0, 0]));
        assert_eq!(run(MMI1, 0x15, h([1, 5, 0, 0, 0, 0, 0, 0]), h([2, 3, 0, 0, 0, 0, 0, 0])), h([0, 2, 0, 0, 0, 0, 0, 0]));
        assert_eq!(run(MMI1, 0x18, bb([255, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), bb([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])) & 0xFFFF, 0x02FF);
        assert_eq!(run(MMI1, 0x19, bb([0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), bb([1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])) & 0xFFFF, 0x0300);
    }

    #[test]
    fn abs_and_padsbh() {
        assert_eq!(run(MMI1, 0x01, 0, w([0x8000_0000, (-5i32) as u32, 7, 0])), w([0x7FFF_FFFF, 5, 7, 0]));
        assert_eq!(run(MMI1, 0x05, 0, h([0x8000, (-3i16) as u16, 4, 0, 0, 0, 0, 0])), h([0x7FFF, 3, 4, 0, 0, 0, 0, 0]));
        let a = h([10, 10, 10, 10, 10, 10, 10, 10]);
        let b = h([1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(run(MMI1, 0x04, a, b), h([9, 8, 7, 6, 11, 12, 13, 14]));
    }

    #[test]
    fn interleave_and_pack() {
        let a = w([0xA0, 0xA1, 0xA2, 0xA3]);
        let b = w([0xB0, 0xB1, 0xB2, 0xB3]);
        assert_eq!(run(MMI0, 0x12, a, b), w([0xB0, 0xA0, 0xB1, 0xA1]));
        assert_eq!(run(MMI1, 0x12, a, b), w([0xB2, 0xA2, 0xB3, 0xA3]));
        assert_eq!(run(MMI0, 0x13, a, b), w([0xB0, 0xB2, 0xA0, 0xA2]));
        let ha = h([0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7]);
        let hb = h([0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7]);
        assert_eq!(run(MMI0, 0x16, ha, hb), h([0xB0, 0xA0, 0xB1, 0xA1, 0xB2, 0xA2, 0xB3, 0xA3]));
        assert_eq!(run(MMI1, 0x16, ha, hb), h([0xB4, 0xA4, 0xB5, 0xA5, 0xB6, 0xA6, 0xB7, 0xA7]));
        assert_eq!(run(MMI0, 0x17, ha, hb), h([0xB0, 0xB2, 0xB4, 0xB6, 0xA0, 0xA2, 0xA4, 0xA6]));
        let mut x = [0u8; 16];
        let mut y = [0u8; 16];
        for i in 0..16 {
            x[i] = 0xA0 + i as u8;
            y[i] = 0xB0 + i as u8;
        }
        let lo = run(MMI0, 0x1A, bb(x), bb(y));
        assert_eq!(lo & 0xFFFF_FFFF, 0xA1B1_A0B0);
        let up = run(MMI1, 0x1A, bb(x), bb(y));
        assert_eq!(up & 0xFFFF, 0xA8B8);
        let pk = run(MMI0, 0x1B, bb(x), bb(y));
        assert_eq!(pk & 0xFF_FFFF, 0xB4B2B0);
        assert_eq!((pk >> 64) & 0xFF_FFFF, 0xA4A2A0);
        // PINTH / PINTEH
        assert_eq!(run(MMI2, 0x0A, ha, hb), h([0xB0, 0xA4, 0xB1, 0xA5, 0xB2, 0xA6, 0xB3, 0xA7]));
        assert_eq!(run(MMI3, 0x0A, ha, hb), h([0xB0, 0xA0, 0xB2, 0xA2, 0xB4, 0xA4, 0xB6, 0xA6]));
        // PCPYLD / PCPYUD
        let a64 = (0x1111u128) | (0x2222u128 << 64);
        let b64 = (0x3333u128) | (0x4444u128 << 64);
        assert_eq!(run(MMI2, 0x0E, a64, b64), 0x3333 | (0x1111u128 << 64));
        assert_eq!(run(MMI3, 0x0E, a64, b64), 0x2222 | (0x4444u128 << 64));
    }

    #[test]
    fn pext5_ppac5() {
        let px = 0x8000 | (0x1F << 10) | (0x0A << 5) | 0x03;
        let r = run(MMI0, 0x1E, 0, w([px, 0, 0, 0]));
        assert_eq!(r as u32, 0x8000_0000 | (0x1F << 19) | (0x0A << 11) | (0x03 << 3));
        let back = run(MMI0, 0x1F, 0, r);
        assert_eq!(back as u32, px);
    }

    #[test]
    fn logic_and_perm() {
        let a = 0xF0F0u128 | (0xFFu128 << 100);
        let b = 0xFF00u128;
        assert_eq!(run(MMI2, 0x12, a, b), a & b);
        assert_eq!(run(MMI2, 0x13, a, b), a ^ b);
        assert_eq!(run(MMI3, 0x12, a, b), a | b);
        assert_eq!(run(MMI3, 0x13, a, b), !(a | b));
        let ha = h([0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(run(MMI2, 0x1A, 0, ha), h([2, 1, 0, 3, 6, 5, 4, 7]));
        assert_eq!(run(MMI2, 0x1B, 0, ha), h([3, 2, 1, 0, 7, 6, 5, 4]));
        assert_eq!(run(MMI3, 0x1A, 0, ha), h([0, 2, 1, 3, 4, 6, 5, 7]));
        assert_eq!(run(MMI3, 0x1B, 0, ha), h([0, 0, 0, 0, 4, 4, 4, 4]));
        let wa = w([0, 1, 2, 3]);
        assert_eq!(run(MMI2, 0x1E, 0, wa), w([2, 1, 0, 3]));
        assert_eq!(run(MMI2, 0x1F, 0, wa), w([1, 2, 0, 3]));
        assert_eq!(run(MMI3, 0x1E, 0, wa), w([0, 2, 1, 3]));
    }

    #[test]
    fn shifts() {
        let mut ee = Ee::new();
        ee.gpr[2] = h([0x8001, 0x0002, 0, 0, 0, 0, 0, 0x8000]);
        execute(&mut ee, enc(0x34, 4, 0, 2, 3)); // PSLLH 4
        assert_eq!(ee.gpr[3], h([0x0010, 0x0020, 0, 0, 0, 0, 0, 0]));
        execute(&mut ee, enc(0x36, 4, 0, 2, 3)); // PSRLH
        assert_eq!(ee.gpr[3], h([0x0800, 0x0000, 0, 0, 0, 0, 0, 0x0800]));
        execute(&mut ee, enc(0x37, 4, 0, 2, 3)); // PSRAH
        assert_eq!(ee.gpr[3], h([0xF800, 0, 0, 0, 0, 0, 0, 0xF800]));
        ee.gpr[2] = w([0x8000_0001, 2, 3, 0xFFFF_FFF0]);
        execute(&mut ee, enc(0x3C, 31, 0, 2, 3)); // PSLLW
        assert_eq!(ee.gpr[3], w([0x8000_0000, 0, 0x8000_0000, 0]));
        execute(&mut ee, enc(0x3E, 4, 0, 2, 3)); // PSRLW
        assert_eq!(ee.gpr[3], w([0x0800_0000, 0, 0, 0x0FFF_FFFF]));
        execute(&mut ee, enc(0x3F, 4, 0, 2, 3)); // PSRAW
        assert_eq!(ee.gpr[3], w([0xF800_0000, 0, 0, 0xFFFF_FFFF]));
        // variable shifts
        ee.gpr[1] = w([4, 0, 36, 0]);
        ee.gpr[2] = w([0x8000_0010, 0, 0x8000_0010, 0]);
        execute(&mut ee, enc(MMI2, 2, 1, 2, 3)); // PSLLVW
        assert_eq!(ee.gpr[3] as u64, 0x0000_0100);
        assert_eq!((ee.gpr[3] >> 64) as u64, 0x0000_0000_0000_0100); // shift by 36&31=4
        execute(&mut ee, enc(MMI2, 3, 1, 2, 3)); // PSRLVW
        assert_eq!(ee.gpr[3] as u64, 0x0800_0001);
        execute(&mut ee, enc(MMI3, 3, 1, 2, 3)); // PSRAVW
        assert_eq!(ee.gpr[3] as u64, 0xFFFF_FFFF_F800_0001);
    }

    #[test]
    fn plzcw() {
        let mut ee = Ee::new();
        ee.gpr[1] = w([0, 0xFFFF_FFFF, 1, 0x8000_0000]);
        execute(&mut ee, enc(0x04, 0, 1, 0, 3));
        assert_eq!(ee.gpr[3] as u32, 31);
        assert_eq!((ee.gpr[3] >> 32) as u32, 31);
        ee.gpr[1] = w([1, 0x4000_0000, 0, 0]);
        execute(&mut ee, enc(0x04, 0, 1, 0, 3));
        assert_eq!(ee.gpr[3] as u32, 30);
        assert_eq!((ee.gpr[3] >> 32) as u32, 0);
    }

    #[test]
    fn madd_family() {
        let mut ee = Ee::new();
        ee.gpr[1] = (-3i32) as u32 as u128;
        ee.gpr[2] = 5;
        ee.lo = 100;
        assert_eq!(execute(&mut ee, enc(0x00, 0, 1, 2, 3)), 4);
        assert_eq!(ee.lo as u64, 85);
        assert_eq!(ee.gpr[3] as u64, 85);
        assert_eq!(ee.hi as u64, 0);
        // MADD1 operates on upper half only
        ee.lo = 0;
        ee.hi = 0;
        execute(&mut ee, enc(0x20, 0, 1, 2, 4));
        assert_eq!((ee.lo >> 64) as u64, (-15i64) as u64);
        assert_eq!((ee.hi >> 64) as u64, 0xFFFF_FFFF_FFFF_FFFF);
        assert_eq!(ee.lo as u64, 0);
        // MADDU
        let mut ee = Ee::new();
        ee.gpr[1] = 0xFFFF_FFFF;
        ee.gpr[2] = 2;
        execute(&mut ee, enc(0x01, 0, 1, 2, 0));
        assert_eq!(ee.lo as u64, 0xFFFF_FFFF_FFFF_FFFE);
        assert_eq!(ee.hi as u64, 1);
        execute(&mut ee, enc(0x21, 0, 1, 2, 0));
        assert_eq!((ee.hi >> 64) as u64, 1);
    }

    #[test]
    fn hilo1_moves_and_mult() {
        let mut ee = Ee::new();
        ee.gpr[1] = 0xDEAD_BEEF_1234_5678;
        execute(&mut ee, enc(0x11, 0, 1, 0, 0)); // MTHI1
        execute(&mut ee, enc(0x13, 0, 1, 0, 0)); // MTLO1
        assert_eq!((ee.hi >> 64) as u64, 0xDEAD_BEEF_1234_5678);
        assert_eq!(ee.hi as u64, 0);
        execute(&mut ee, enc(0x10, 0, 0, 0, 5)); // MFHI1
        execute(&mut ee, enc(0x12, 0, 0, 0, 6)); // MFLO1
        assert_eq!(ee.gpr[5] as u64, 0xDEAD_BEEF_1234_5678);
        assert_eq!(ee.gpr[6] as u64, 0xDEAD_BEEF_1234_5678);
        // MULT1
        ee.gpr[1] = (-2i32) as u32 as u128;
        ee.gpr[2] = 0x4000_0000;
        assert_eq!(execute(&mut ee, enc(0x18, 0, 1, 2, 7)), 4);
        assert_eq!((ee.lo >> 64) as u64, 0xFFFF_FFFF_8000_0000);
        assert_eq!((ee.hi >> 64) as u64, 0xFFFF_FFFF_FFFF_FFFF);
        assert_eq!(ee.gpr[7] as u64, 0xFFFF_FFFF_8000_0000);
        // MULTU1
        ee.gpr[1] = 0xFFFF_FFFF;
        ee.gpr[2] = 0xFFFF_FFFF;
        execute(&mut ee, enc(0x19, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as u64, 1);
        assert_eq!((ee.hi >> 64) as u64, 0xFFFF_FFFF_FFFF_FFFE);
    }

    #[test]
    fn div1_edges() {
        let mut ee = Ee::new();
        ee.gpr[1] = (-7i32) as u32 as u128;
        ee.gpr[2] = 2;
        assert_eq!(execute(&mut ee, enc(0x1A, 0, 1, 2, 0)), 37);
        assert_eq!((ee.lo >> 64) as i64, -3);
        assert_eq!((ee.hi >> 64) as i64, -1);
        // by zero
        ee.gpr[2] = 0;
        execute(&mut ee, enc(0x1A, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as i64, 1);
        assert_eq!((ee.hi >> 64) as i64, -7);
        ee.gpr[1] = 7;
        execute(&mut ee, enc(0x1A, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as i64, -1);
        // MIN / -1
        ee.gpr[1] = 0x8000_0000;
        ee.gpr[2] = 0xFFFF_FFFF;
        execute(&mut ee, enc(0x1A, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as i64, i32::MIN as i64);
        assert_eq!((ee.hi >> 64) as i64, 0);
        // DIVU1
        ee.gpr[1] = 10;
        ee.gpr[2] = 3;
        execute(&mut ee, enc(0x1B, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as u64, 3);
        assert_eq!((ee.hi >> 64) as u64, 1);
        ee.gpr[2] = 0;
        execute(&mut ee, enc(0x1B, 0, 1, 2, 0));
        assert_eq!((ee.lo >> 64) as i64, -1);
        assert_eq!((ee.hi >> 64) as u64, 10);
        // lower half untouched
        assert_eq!(ee.lo as u64, 0);
    }

    #[test]
    fn pmfhl_pmthl() {
        let mut ee = Ee::new();
        ee.lo = w([0x10, 0x11, 0x12, 0x13]);
        ee.hi = w([0x20, 0x21, 0x22, 0x23]);
        execute(&mut ee, enc(0x30, 0, 0, 0, 3));
        assert_eq!(ee.gpr[3], w([0x10, 0x20, 0x12, 0x22]));
        execute(&mut ee, enc(0x30, 1, 0, 0, 3));
        assert_eq!(ee.gpr[3], w([0x11, 0x21, 0x13, 0x23]));
        // SLW saturation
        ee.lo = w([0xFFFF_FFFF, 0, 0x5, 0]);
        ee.hi = w([0x1, 0, 0xFFFF_FFFF, 0]);
        execute(&mut ee, enc(0x30, 2, 0, 0, 3));
        assert_eq!(ee.gpr[3] as u64, 0x7FFF_FFFF);
        assert_eq!((ee.gpr[3] >> 64) as u64, 0xFFFF_FFFF_8000_0000);
        ee.lo = w([0x0000_0005, 0, 0xFFFF_FFFF, 0]);
        ee.hi = w([0, 0, 0xFFFF_FFFF, 0]);
        execute(&mut ee, enc(0x30, 2, 0, 0, 3));
        assert_eq!(ee.gpr[3] as u64, 5);
        assert_eq!((ee.gpr[3] >> 64) as u64, 0xFFFF_FFFF_FFFF_FFFF);
        // LH
        ee.lo = h([1, 2, 3, 4, 5, 6, 7, 8]);
        ee.hi = h([11, 12, 13, 14, 15, 16, 17, 18]);
        execute(&mut ee, enc(0x30, 3, 0, 0, 3));
        assert_eq!(ee.gpr[3], h([1, 3, 11, 13, 5, 7, 15, 17]));
        // SH
        ee.lo = w([0x8000, 0x1_0000, 0xFFFF_0000, 5]);
        ee.hi = w([0xFFFF_8000, 7, 0x7FFF, 0x8000_0000]);
        execute(&mut ee, enc(0x30, 4, 0, 0, 3));
        assert_eq!(ee.gpr[3], h([0x7FFF, 0x7FFF, 0x8000, 7, 0x8000, 5, 0x7FFF, 0x8000]));
        // PMTHL
        ee.gpr[1] = w([1, 2, 3, 4]);
        ee.lo = w([9, 9, 9, 9]);
        ee.hi = w([8, 8, 8, 8]);
        execute(&mut ee, enc(0x31, 0, 1, 0, 0));
        assert_eq!(ee.lo, w([1, 9, 3, 9]));
        assert_eq!(ee.hi, w([2, 8, 4, 8]));
    }

    #[test]
    fn pmult_w() {
        let mut ee = Ee::new();
        ee.gpr[1] = w([(-3i32) as u32, 0, 0x1_0000, 0]);
        ee.gpr[2] = w([4, 0, 0x1_0000, 0]);
        assert_eq!(execute(&mut ee, enc(MMI2, 0x0C, 1, 2, 3)), 4);
        assert_eq!(ee.lo as u64, (-12i64) as u64);
        assert_eq!(ee.hi as u64, u64::MAX);
        assert_eq!((ee.lo >> 64) as u64, 0); // 0x1_0000_0000 -> lo = 0
        assert_eq!((ee.hi >> 64) as u64, 1);
        assert_eq!(ee.gpr[3] as u64, (-12i64) as u64);
        assert_eq!((ee.gpr[3] >> 64) as u64, 0x1_0000_0000);
        // PMADDW accumulates
        execute(&mut ee, enc(MMI2, 0x00, 1, 2, 3));
        assert_eq!(ee.lo as u64, (-24i64) as u64);
        // PMSUBW
        execute(&mut ee, enc(MMI2, 0x04, 1, 2, 3));
        assert_eq!(ee.lo as u64, (-12i64) as u64);
        // unsigned
        ee.gpr[1] = w([0xFFFF_FFFF, 0, 2, 0]);
        ee.gpr[2] = w([0xFFFF_FFFF, 0, 3, 0]);
        execute(&mut ee, enc(MMI3, 0x0C, 1, 2, 3)); // PMULTUW
        assert_eq!(ee.gpr[3] as u64, 0xFFFF_FFFE_0000_0001);
        assert_eq!(ee.lo as u64, 1);
        assert_eq!(ee.hi as u64, 0xFFFF_FFFF_FFFF_FFFE);
        assert_eq!((ee.gpr[3] >> 64) as u64, 6);
        execute(&mut ee, enc(MMI3, 0x00, 1, 2, 3)); // PMADDUW
        assert_eq!((ee.gpr[3] >> 64) as u64, 12);
    }

    #[test]
    fn pmult_h() {
        let mut ee = Ee::new();
        ee.gpr[1] = h([1, 2, 3, 4, 5, 6, 7, 0xFFFF]);
        ee.gpr[2] = h([10, 10, 10, 10, 10, 10, 10, 10]);
        assert_eq!(execute(&mut ee, enc(MMI2, 0x1C, 1, 2, 3)), 4);
        assert_eq!(ee.gpr[3], w([10, 30, 50, 70]));
        assert_eq!(ul(ee.lo, 1), 20);
        assert_eq!(ul(ee.hi, 1), 40);
        assert_eq!(ul(ee.lo, 3), 60);
        assert_eq!(ul(ee.hi, 3), (-10i32) as u32);
        execute(&mut ee, enc(MMI2, 0x10, 1, 2, 3)); // PMADDH
        assert_eq!(ee.gpr[3], w([20, 60, 100, 140]));
        execute(&mut ee, enc(MMI2, 0x14, 1, 2, 3)); // PMSUBH
        assert_eq!(ee.gpr[3], w([10, 30, 50, 70]));
        execute(&mut ee, enc(MMI2, 0x11, 1, 2, 3)); // PHMADH
        assert_eq!(ee.gpr[3], w([30, 70, 110, 60]));
        execute(&mut ee, enc(MMI2, 0x15, 1, 2, 3)); // PHMSBH
        assert_eq!(ee.gpr[3], w([10, 10, 10, (-80i32) as u32]));
    }

    #[test]
    fn pdiv_family() {
        let mut ee = Ee::new();
        ee.gpr[1] = w([(-7i32) as u32, 0, 0x8000_0000, 0]);
        ee.gpr[2] = w([2, 0, 0xFFFF_FFFF, 0]);
        assert_eq!(execute(&mut ee, enc(MMI2, 0x0D, 1, 2, 0)), 37);
        assert_eq!(ee.lo as u64, (-3i64) as u64);
        assert_eq!(ee.hi as u64, (-1i64) as u64);
        assert_eq!((ee.lo >> 64) as i64, i32::MIN as i64);
        assert_eq!((ee.hi >> 64) as u64, 0);
        ee.gpr[2] = w([0, 0, 0, 0]);
        execute(&mut ee, enc(MMI2, 0x0D, 1, 2, 0));
        assert_eq!(ee.lo as u64, 1);
        assert_eq!(ee.hi as u64, (-7i64) as u64);
        // PDIVUW
        ee.gpr[1] = w([10, 0, 7, 0]);
        ee.gpr[2] = w([3, 0, 0, 0]);
        execute(&mut ee, enc(MMI3, 0x0D, 1, 2, 0));
        assert_eq!(ee.lo as u64, 3);
        assert_eq!(ee.hi as u64, 1);
        assert_eq!((ee.lo >> 64) as i64, -1);
        assert_eq!((ee.hi >> 64) as u64, 7);
        // PDIVBW
        ee.gpr[1] = w([100, (-100i32) as u32, 7, 0x8000_0000]);
        ee.gpr[2] = 0xFFFF; // -1 as halfword
        assert_eq!(execute(&mut ee, enc(MMI2, 0x1D, 1, 2, 0)), 37);
        assert_eq!(ul(ee.lo, 0), (-100i32) as u32);
        assert_eq!(ul(ee.lo, 1), 100);
        assert_eq!(ul(ee.lo, 3), 0x8000_0000);
        assert_eq!(ul(ee.hi, 3), 0);
        ee.gpr[2] = 7;
        execute(&mut ee, enc(MMI2, 0x1D, 1, 2, 0));
        assert_eq!(ul(ee.lo, 0), 14);
        assert_eq!(ul(ee.hi, 0), 2);
    }

    #[test]
    fn hilo_parallel_moves() {
        let mut ee = Ee::new();
        ee.gpr[1] = 0x1234_5678_9ABC_DEF0_1111_2222_3333_4444;
        execute(&mut ee, enc(MMI3, 0x08, 1, 0, 0)); // PMTHI
        execute(&mut ee, enc(MMI3, 0x09, 1, 0, 0)); // PMTLO
        assert_eq!(ee.hi, ee.gpr[1]);
        assert_eq!(ee.lo, ee.gpr[1]);
        execute(&mut ee, enc(MMI2, 0x08, 0, 0, 4)); // PMFHI
        execute(&mut ee, enc(MMI2, 0x09, 0, 0, 5)); // PMFLO
        assert_eq!(ee.gpr[4], ee.gpr[1]);
        assert_eq!(ee.gpr[5], ee.gpr[1]);
    }

    #[test]
    fn qfsrv_test() {
        let mut ee = Ee::new();
        ee.gpr[1] = 0xAAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA;
        ee.gpr[2] = 0x0123_4567_89AB_CDEF_0123_4567_89AB_CDEF;
        ee.sa = 0;
        execute(&mut ee, enc(MMI1, 0x1B, 1, 2, 3));
        assert_eq!(ee.gpr[3], ee.gpr[2]);
        ee.sa = 8;
        execute(&mut ee, enc(MMI1, 0x1B, 1, 2, 3));
        assert_eq!(ee.gpr[3], (ee.gpr[2] >> 8) | (ee.gpr[1] << 120));
        ee.sa = 64;
        execute(&mut ee, enc(MMI1, 0x1B, 1, 2, 3));
        assert_eq!(ee.gpr[3] as u64, 0x0123_4567_89AB_CDEF);
        assert_eq!((ee.gpr[3] >> 64) as u64, 0xAAAA_AAAA_AAAA_AAAA);
    }
}
