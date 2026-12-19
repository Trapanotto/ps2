//! WebAssembly building blocks for PS2 vector-unit float semantics (`crate::vu::float`),
//! shared by the EE JIT's inline COP2 code and the VU1 recompiler (`crate::vu::jit`).
//!
//! All functions emit into a `Func` and use caller-provided scratch locals, so the same
//! code sequences (and therefore the same bit-exact results) are produced by both users.

use super::wasm::{op::*, simd::*, Func};

pub const SIGN: u32 = 0x8000_0000;
pub const EXPM: u32 = 0x7F80_0000;
pub const MAXF: u32 = 0x7F7F_FFFF;
pub const MANT: u32 = 0x007F_FFFF;
/// `f32::MIN_POSITIVE as f64` (2^-126) in both f64x2 lanes.
const MINPOS2: [u32; 4] = [0, 0x3810_0000, 0, 0x3810_0000];
const MINPOS: f64 = 1.1754943508222875e-38;

pub const HI_SH: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
const JOIN: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const LOW32: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
const REV: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

/// Lane mask of a dest field (bit 3 = x .. bit 0 = w).
pub fn dmask(d: u8) -> [u32; 4] {
    core::array::from_fn(|i| if d & (8 >> i) != 0 { u32::MAX } else { 0 })
}

/// Shuffle that broadcasts lane `k` of the first operand.
pub fn bcast(k: u8) -> [u8; 16] {
    core::array::from_fn(|j| 4 * k + (j as u8 & 3))
}

/// v128 on the stack -> `float::cv` of each lane. `t`: three v128 scratch locals.
pub fn cvv(f: &mut Func, t: [u32; 3]) {
    let [t0, t1, t2] = t;
    f.set(t0);
    f.get(t0).vconst([SIGN; 4]).v(V128_AND);
    f.get(t0).vconst([EXPM; 4]).v(V128_AND).tee(t1).vconst([EXPM; 4]).v(I32X4_EQ).tee(t2);
    f.vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
    f.get(t0);
    f.get(t1).vconst([0; 4]).v(I32X4_EQ).get(t2).v(V128_OR);
    f.v(V128_BITSELECT);
}

/// Push the low two f32 lanes of v128 local `x` promoted to f64x2.
pub fn lo(f: &mut Func, x: u32) {
    f.get(x).v(F64X2_PROMOTE_LOW_F32X4);
}

/// Push the high two f32 lanes of v128 local `x` promoted to f64x2.
pub fn hi(f: &mut Func, x: u32) {
    f.get(x).get(x).shuffle(HI_SH).v(F64X2_PROMOTE_LOW_F32X4);
}

/// Scratch locals of [`vclamp`].
#[derive(Clone, Copy)]
pub struct ClampLocals {
    /// Two v128 temporaries.
    pub t: [u32; 2],
    /// v128 locals: result candidate, tiny, zero exponent, overflow, zero-like.
    pub s: [u32; 5],
    /// i32 outputs: MAC flags and Z/S/U/O summary (only with a dest mask).
    pub mac: u32,
    pub zsuo: u32,
}

/// `float::clamp64` of the f64x2 halves in locals `lo` / `hi`: pushes the result bits.
/// With a dest mask, also leaves the MAC flags in `c.mac` and the Z/S/U/O summary in
/// `c.zsuo`.
pub fn vclamp(f: &mut Func, lo: u32, hi: u32, dm: Option<u8>, c: ClampLocals) {
    let [t0, t1] = c.t;
    let [v, tiny, m0e, mo, mz] = c.s;
    f.get(lo).v(F32X4_DEMOTE_F64X2_ZERO).get(hi).v(F32X4_DEMOTE_F64X2_ZERO).shuffle(JOIN).set(v);
    for x in [lo, hi] {
        f.get(x).v(F64X2_ABS).vconst(MINPOS2).v(F64X2_LT);
        f.get(x).vconst([0; 4]).v(F64X2_NE).v(V128_AND);
    }
    f.shuffle(LOW32).set(tiny);
    f.get(v).vconst([EXPM; 4]).v(V128_AND).tee(t0).vconst([0; 4]).v(I32X4_EQ).set(m0e);
    f.get(t0).vconst([EXPM; 4]).v(I32X4_EQ).set(mo);
    f.get(m0e).get(tiny).v(V128_OR).set(mz);
    // result = zero-like ? sign : overflow ? sign | MAX : v
    f.get(v).vconst([SIGN; 4]).v(V128_AND).get(mo).vconst([MAXF; 4]).v(V128_AND).v(V128_OR);
    f.get(v);
    f.get(mz).get(mo).v(V128_OR);
    f.v(V128_BITSELECT);
    if let Some(d) = dm {
        let m = dmask(d);
        f.get(mz).vconst(m).v(V128_AND);
        f.get(v).i32c(31).v(I32X4_SHR_S).vconst(m).v(V128_AND);
        f.v(I16X8_NARROW_I32X4_S);
        f.get(tiny).get(m0e).get(v).vconst([MANT; 4]).v(V128_AND).vconst([0; 4]).v(I32X4_NE).v(V128_AND).v(V128_OR);
        f.vconst(m).v(V128_AND);
        f.get(mo).vconst(m).v(V128_AND);
        f.v(I16X8_NARROW_I32X4_S);
        f.v(I8X16_NARROW_I16X8_S).tee(t1).get(t1).shuffle(REV).v(I8X16_BITMASK).set(c.mac);
        f.get(t1).vconst([0; 4]).v(I32X4_NE).v(I32X4_BITMASK).set(c.zsuo);
    }
}

/// Scalar `float::cv` of the i32 on the stack (uses i32 local `t`).
pub fn cvs(f: &mut Func, t: u32) {
    f.tee(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
    f.get(t).u32c(SIGN).op(I32_AND);
    f.get(t);
    f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(SELECT);
    f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
}

/// Scalar `float::clamp64(r).0` of the f64 on the stack (uses f64 local `r`, i32 local `t`).
pub fn clamp64s(f: &mut Func, r: u32, t: u32) {
    f.tee(r).op(F32_DEMOTE_F64).op(I32_REINTERPRET_F32).set(t);
    f.get(t).u32c(SIGN).op(I32_AND);
    f.get(t).u32c(SIGN).op(I32_AND).u32c(MAXF).op(I32_OR);
    f.get(t);
    f.get(t).u32c(EXPM).op(I32_AND).u32c(EXPM).op(I32_EQ).op(SELECT);
    f.get(r).f64c(0.0).op(F64_NE);
    f.get(r).op(F64_ABS).f64c(MINPOS).op(F64_LT).op(I32_AND);
    f.get(t).u32c(EXPM).op(I32_AND).op(I32_EQZ).op(I32_OR);
    f.op(SELECT);
}
