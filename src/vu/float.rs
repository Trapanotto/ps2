//! PS2 float conventions for the VUs (same rules as the EE FPU, see src/ee/fpu.rs):
//! exponent 255 operands read as +-FLT_MAX, denormal operands read as signed zero; results
//! overflowing clamp to +-FLT_MAX (O flag), underflowing results become signed zero (U and Z).
//! FMAC results are rounded toward zero in the accurate float mode (see `rz`) and to nearest
//! in the fast mode (the default; see `fmac`); FDIV and EFU results always to nearest.

pub const MAXF: u32 = 0x7F7F_FFFF;

/// Per-component flag bits returned by [`clamp`].
pub const FZ: u32 = 1;
pub const FS: u32 = 2;
pub const FU: u32 = 4;
pub const FO: u32 = 8;

/// Raw bits -> PS2 float.
#[inline]
pub fn cv(x: u32) -> f32 {
    let e = (x >> 23) & 0xFF;
    if e == 255 {
        f32::from_bits((x & 0x8000_0000) | MAXF)
    } else if e == 0 {
        f32::from_bits(x & 0x8000_0000)
    } else {
        f32::from_bits(x)
    }
}

/// Arithmetic result -> (PS2 bits, Z/S/U/O flags).
#[inline]
pub fn clamp(r: f32) -> (u32, u32) {
    let v = r.to_bits();
    let s = v & 0x8000_0000;
    let sf = if s != 0 { FS } else { 0 };
    if r == 0.0 {
        return (v, FZ | sf);
    }
    match (v >> 23) & 0xFF {
        0 => (s, FZ | FU | sf),
        255 => (s | MAXF, FO | sf),
        _ => (v, sf),
    }
}


/// Clamp a f64 computation to PS2 float bits (no flags).
#[inline]
pub fn from_f64(r: f64) -> u32 {
    clamp(r as f32).0
}

/// MAC flag bits for component `i` (0 = x .. 3 = w) from [`clamp`] flags.
#[inline]
pub fn mac_bits(f: u32, i: usize) -> u16 {
    let b = 3 - i;
    let mut m = 0u16;
    if f & FZ != 0 {
        m |= 1 << b;
    }
    if f & FS != 0 {
        m |= 1 << (4 + b);
    }
    if f & FU != 0 {
        m |= 1 << (8 + b);
    }
    if f & FO != 0 {
        m |= 1 << (12 + b);
    }
    m
}

/// f64 intermediate -> (PS2 bits, Z/S/U/O flags), rounded to nearest. Detects underflow of
/// results that would round to zero in f32.
#[inline]
pub fn clamp64(r: f64) -> (u32, u32) {
    if r != 0.0 && r.abs() < f32::MIN_POSITIVE as f64 {
        let s = if r < 0.0 { 0x8000_0000 } else { 0 };
        return (s, FZ | FU | if s != 0 { FS } else { 0 });
    }
    clamp(r as f32)
}

// ---- round toward zero -------------------------------------------------------------------
//
// The FMAC units of the FPU and the VUs do not round to nearest: the EE and VU manuals give
// round-toward-zero (truncation) as the only rounding mode of the adders and multipliers. The
// emulation computes every such result exactly in f64 (a product of two f32 needs 48 bits; an
// aligned sum, see `align`, at most 27) and then truncates it to f32 precision by clearing the
// 29 low mantissa bits of the f64, which is exact truncation for every normal f32 result.
// Overflow and underflow are then judged on that truncated value: |r| >= 2^128 overflows
// (values between FLT_MAX and 2^128 truncate to FLT_MAX without O), 0 < |r| < 2^-126
// underflows. DIV / SQRT / RSQRT (and the EFU) keep round-to-nearest, see `lower.rs` /
// `fpu.rs`.

/// f64 mantissa bits below f32 precision.
const RZ_LOW: u64 = 0x1FFF_FFFF;

/// Truncate an f64 toward zero to f32 precision (the result is still an f64).
#[inline]
pub fn rz(r: f64) -> f64 {
    f64::from_bits(r.to_bits() & !RZ_LOW)
}

/// Exact f64 result -> (PS2 bits, Z/S/U/O flags), rounding toward zero.
#[inline]
pub fn clamp_rz(r: f64) -> (u32, u32) {
    clamp64(rz(r))
}

/// Operand alignment of the PS2 adders before ADD / SUB (and the accumulate step of MADD /
/// MSUB): the operand with the smaller exponent keeps only the bits down to one position
/// below the last mantissa bit of the larger one (a single guard bit, no sticky bit); with an
/// exponent difference of 25 or more nothing but its sign is left. This is the behaviour
/// measured on hardware by the PS2 emulation community for the EE FPU (it is not in Sony's
/// manuals); the VU adders are assumed to be built the same way. Both operands must already
/// be `cv` values. The two results add / subtract exactly in f64.
#[inline]
pub fn align(a: f32, b: f32) -> (f64, f64) {
    let (x, y) = (a.to_bits(), b.to_bits());
    let (ex, ey) = ((x >> 23) & 0xFF, (y >> 23) & 0xFF);
    let cut = |v: u32, d: u32| match d {
        0 => v,
        1..=24 => v & (u32::MAX << (d - 1)),
        _ => v & 0x8000_0000,
    };
    if ex >= ey {
        (a as f64, f32::from_bits(cut(y, ex - ey)) as f64)
    } else {
        (f32::from_bits(cut(x, ey - ex)) as f64, b as f64)
    }
}

/// `a + b` (or `a - b` with `sub`) of two `cv` values as the PS2 adder computes it, before
/// rounding: exact in f64.
#[inline]
pub fn add_exact(a: f32, b: f32, sub: bool) -> f64 {
    let (x, y) = align(a, b);
    if sub {
        x - y
    } else {
        x + y
    }
}

/// Ordering key of a raw float word as a sign-magnitude integer: MAX / MIN (FPU MAX.S /
/// MIN.S, VU MAX / MINI) compare the raw words this way, so -0 < +0 and exponent-255 words
/// are larger than FLT_MAX. Compare keys as i32.
#[inline]
pub fn smkey(x: u32) -> i32 {
    (x ^ (((x as i32) >> 31) as u32 >> 1)) as i32
}

// ---- float modes -------------------------------------------------------------------------
//
// `acc` = accurate mode (`System::set_float_accurate`): truncation and guard-bit alignment as
// above. Fast mode (`acc` false) rounds every FMAC result to nearest like the host (exact f64
// result, one rounding to f32) and adds without alignment; underflow is still judged on the
// exact value (`clamp64`).

/// FMAC result -> (PS2 bits, Z/S/U/O flags) in the given mode.
#[inline]
pub fn fmac(r: f64, acc: bool) -> (u32, u32) {
    if acc {
        clamp_rz(r)
    } else {
        clamp64(r)
    }
}

/// Product stage of MADD / MSUB / OPMSUB (no flags) in the given mode.
#[inline]
pub fn fix(r: f64, acc: bool) -> f32 {
    f32::from_bits(fmac(r, acc).0)
}

/// `a + b` / `a - b` of two `cv` values before rounding, in the given mode.
#[inline]
pub fn add(a: f32, b: f32, sub: bool, acc: bool) -> f64 {
    if acc {
        add_exact(a, b, sub)
    } else if sub {
        a as f64 - b as f64
    } else {
        a as f64 + b as f64
    }
}

/// Integer (exact in f64) -> f32 in the given mode (ITOF, CVT.S.W).
#[inline]
pub fn to_f32(r: f64, acc: bool) -> f32 {
    if acc {
        rz(r) as f32
    } else {
        r as f32
    }
}
