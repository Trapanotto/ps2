//! PS2 float conventions for the VUs (same rules as the EE FPU, see src/ee/fpu.rs):
//! exponent 255 operands read as +-FLT_MAX, denormal operands read as signed zero; results
//! overflowing clamp to +-FLT_MAX (O flag), underflowing results become signed zero (U and Z).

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

/// f64 intermediate -> (PS2 bits, Z/S/U/O flags). Detects underflow of results that would
/// round to zero in f32.
#[inline]
pub fn clamp64(r: f64) -> (u32, u32) {
    if r != 0.0 && r.abs() < f32::MIN_POSITIVE as f64 {
        let s = if r < 0.0 { 0x8000_0000 } else { 0 };
        return (s, FZ | FU | if s != 0 { FS } else { 0 });
    }
    clamp(r as f32)
}

/// Flush/clamp an intermediate product to the PS2 float range (no flags).
#[inline]
pub fn fix64(r: f64) -> f64 {
    f32::from_bits(clamp64(r).0) as f64
}
